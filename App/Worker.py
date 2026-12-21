from tqdm import tqdm
import os
import json
import torch
import cv2 as cv
import numpy as np
from datetime import datetime, timezone
from celery import Celery
import redis
from minio import Minio
from pymongo import MongoClient
from typing import Optional, Dict, Any, List, cast
import uuid
# Importy Twoich modeli
from Analisis import HTRVocabulary
from Models.DeepCapsNetCharRecognition import CapsNet
from Models.ResNetCRNNWordRecognition import ResNetCRNN
from Preprocessing.Preprocessing import Preprocessing as ImagePreprocessor

# Poprawione importy klas z odpowiednich plików
from App.CRNNCNTRHCR import (
    CRNNInferencePipeline,
    LineToWordSegmentor,
    PageToLineSegmentor
)
from Models.TransformerDictionaryRefinement import CascadeRefinementNetwork, TransformerRefiner

# Konfiguracja
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
MONGO_URL = os.getenv("MONGO_URL", "mongodb://mongodb:27017")
MINIO_URL = os.getenv("MINIO_URL", "minio:9000")

# Dynamiczne ścieżki dla Dockera
HTR_DATA_DIR = os.getenv("HTR_DATA_DIR", os.path.join(os.getenv("BASE_DIR", "/app/Data"), "user_data"))
OUTPUT_ROOT = os.getenv("OUTPUT_DIR", os.path.join(HTR_DATA_DIR, "output_data"))
CHECKPOINT_DIR = os.path.join(OUTPUT_ROOT, "checkpoints")

CRNN_PATH = os.path.join(CHECKPOINT_DIR, "hwr", "WordLevelResNetCRNN.pth")
CAPS_PATH = os.path.join(CHECKPOINT_DIR, "hcr", "CharLevelCapsNet.pth")
TRANSFORMER_PATH = os.path.join(CHECKPOINT_DIR, "transformer", "byt5_htr_refiner_final")

# Klienci
celery_app = Celery(
    'htr_tasks',
    broker=f'redis://{REDIS_HOST}:6379/0',
    backend=f'redis://{REDIS_HOST}:6379/1'
)
redis_client = redis.Redis(host=REDIS_HOST, port=6379, db=0, decode_responses=True)
minio_client = Minio(MINIO_URL, access_key="admin", secret_key="admin123", secure=False)
mongo_client = MongoClient(MONGO_URL)
db = mongo_client["htr_database"]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Inicjalizacja pustego potoku z poprawnym typowaniem
inference_pipe: Optional[CRNNInferencePipeline] = None


class CTCLabelEncoder:
    """ Enkoder dla Workera. """
    def __init__(self, chars: List[str]):
        self.char_to_idx = {char: i + 1 for i, char in enumerate(chars)}
        self.idx_to_char = {i + 1: char for i, char in enumerate(chars)}
        self.idx_to_char[0] = ""
        self.vocab_size = len(chars) + 1


def load_models() -> None:
    """Inicjalizacja kaskady modeli w pamięci GPU Workera."""
    global inference_pipe
    import inspect

    tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Inicjalizacja modeli w Celery Worker.")

    if not os.path.exists(CRNN_PATH):
        tqdm.write(f"BŁĄD: Nie znaleziono wag CRNN pod ścieżką {CRNN_PATH}!")
        return

    # Wczytanie wag CRNN do pamięci GPU
    ckpt = torch.load(CRNN_PATH, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    raw_chars = ckpt.get("char_list") if isinstance(ckpt, dict) else None

    # Inicjalizacja słownika znaków i enkodera CTC
    vocab = HTRVocabulary(characters=tuple(raw_chars)) if raw_chars else HTRVocabulary.default_polish_htr()
    char_list = list(vocab.characters)
    encoder = CTCLabelEncoder(char_list)

    # Inicjalizacja modelu CRNN z odpowiednią liczbą kanałów wejściowych
    in_channels = int(state_dict["cnn.0.weight"].shape[1]) if "cnn.0.weight" in state_dict else 1
    crnn_params = inspect.signature(ResNetCRNN.__init__).parameters
    if "in_channels" in crnn_params:
        model = ResNetCRNN(encoder.vocab_size, in_channels=in_channels).to(device)
    else:
        model = ResNetCRNN(encoder.vocab_size).to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Wczytanie wag CapsNet (preferowany wariant FP16) i Transformera, jeśli istnieją
    caps_fp16_path = CAPS_PATH.replace(".pth", "_fp16.pth")
    resolved_caps_path = (
        caps_fp16_path if os.path.exists(caps_fp16_path)
        else (CAPS_PATH if os.path.exists(CAPS_PATH) else None)
    )
    resolved_trans_path = TRANSFORMER_PATH if os.path.exists(TRANSFORMER_PATH) else None

    # Tworzymy spójny potok inferencyjny (CRNN + CapsNet z [blank] + Transformer + Tuner)
    pipe = CRNNInferencePipeline(
        model,
        char_list,
        device,
        transformer_path=resolved_trans_path,
        caps_weights_path=resolved_caps_path
    )
    pipe.preprocessor = ImagePreprocessor()

    # Aktywacja bazowego CRNN INT8 ONNX, jeśli istnieje
    base_onnx_path = CRNN_PATH.replace(".pth", "_int8.onnx")
    if os.path.exists(base_onnx_path):
        pipe.onnx_path = base_onnx_path
        if hasattr(pipe, "load_onnx_if_exists"):
            pipe.load_onnx_if_exists()

    # Przełączenie CapsNet wyłącznie do FP16 na GPU (lub FP32 na CPU)
    caps_modules = []
    if getattr(pipe, "capsnet", None) is not None:
        caps_modules.append(pipe.capsnet)
    if getattr(pipe, "refiner", None) is not None and getattr(pipe.refiner, "capsnet", None) is not None:
        if pipe.refiner.capsnet not in caps_modules:
            caps_modules.append(pipe.refiner.capsnet)
    for caps_mod in caps_modules:
        caps_mod.to(device)
        if device.type == "cuda":
            caps_mod.half()
        else:
            caps_mod.float()
        caps_mod.eval()

    base_caps_fp16_onnx = CAPS_PATH.replace(".pth", "_fp16.onnx")
    if os.path.exists(base_caps_fp16_onnx):
        pipe.caps_onnx_path = base_caps_fp16_onnx

    # Ustawiamy język dla Transformera i przełączamy bazowy ByT5 na FP16 na GPU
    if pipe.transformer is not None:
        pipe.transformer.language = "pl"
        if getattr(pipe.transformer, "model", None) is not None:
            pipe.transformer.model.to(device)
            if device.type == "cuda":
                pipe.transformer.model.half()
            else:
                pipe.transformer.model.float()
            pipe.transformer.model.eval()

    inference_pipe = pipe
    tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Worker gotowy do pracy (klasy CTC: {encoder.vocab_size}, kanały: {in_channels}).")


@celery_app.task(name="worker.reload_models")
def reload_models_task() -> str:
    """ Przeładowuje wytrenowane wagi kaskady HTR do pamięci GPU po zakończeniu potoku. """
    global inference_pipe
    inference_pipe = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    load_models()
    return "READY" if inference_pipe is not None else "NO_WEIGHTS"


# Inicjalizujemy modele przy starcie Workera
load_models()


def _extract_ink_line_bands(processed: np.ndarray) -> List[tuple]:
    """ Wyznacza rzeczywiste pasma linii tekstu na przetworzonym obrazie strony. """
    ink_mask = (processed < 200).astype(np.uint8)
    row_counts = np.sum(ink_mask, axis=1)
    bands: List[tuple] = []
    in_band = False
    y_start = 0

    for y, count in enumerate(row_counts):
        if count > 0 and not in_band:
            in_band = True
            y_start = y
        elif count == 0 and in_band:
            in_band = False
            if y - y_start >= 4:
                cols = np.where(np.sum(ink_mask[y_start:y, :], axis=0) > 0)[0]
                x_start = int(cols[0]) if cols.size > 0 else 0
                x_end = int(cols[-1]) + 1 if cols.size > 0 else processed.shape[1]
                bands.append((x_start, y_start, max(1, x_end - x_start), y - y_start))

    if in_band and processed.shape[0] - y_start >= 4:
        cols = np.where(np.sum(ink_mask[y_start:, :], axis=0) > 0)[0]
        x_start = int(cols[0]) if cols.size > 0 else 0
        x_end = int(cols[-1]) + 1 if cols.size > 0 else processed.shape[1]
        bands.append((x_start, y_start, max(1, x_end - x_start), processed.shape[0] - y_start))

    return bands


def _unwrap_line_item(
    line_item: Any,
    processed: np.ndarray,
    search_y: int,
    ink_bands: List[tuple],
    l_idx: int,
    total_lines: int
) -> tuple:
    """ Zwraca (line_img, offset_x, offset_y, scale_x_line, scale_y_line, next_search_y). """
    if isinstance(line_item, dict):
        line_img = np.asarray(line_item.get("image"))
        box = line_item.get("box")
        if box is not None and len(box) == 4:
            lx, ly = int(box[0]), int(box[1])
            return line_img, lx, ly, 1.0, 1.0, max(search_y, ly + max(1, line_img.shape[0] // 2))
    elif isinstance(line_item, (tuple, list)) and len(line_item) == 2 and hasattr(line_item[1], "__len__") and len(line_item[1]) == 4:
        line_img = np.asarray(line_item[0])
        lx, ly = int(line_item[1][0]), int(line_item[1][1])
        return line_img, lx, ly, 1.0, 1.0, max(search_y, ly + max(1, line_img.shape[0] // 2))
    else:
        line_img = np.asarray(line_item)

    if line_img.ndim < 2 or line_img.size == 0:
        return line_img, 0, search_y, 1.0, 1.0, search_y

    lh, lw = int(line_img.shape[0]), int(line_img.shape[1])
    proc_h, proc_w = int(processed.shape[0]), int(processed.shape[1])

    # Dopasowanie wzorca wycinka linii w nieodwiedzonej części obrazu strony
    if lh <= (proc_h - search_y) and lw <= proc_w:
        res = cv.matchTemplate(processed[search_y:, :], line_img, cv.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv.minMaxLoc(res)
        if max_val >= 0.80:
            lx = int(max_loc[0])
            ly = int(search_y + max_loc[1])
            return line_img, lx, ly, 1.0, 1.0, max(search_y, ly + max(1, lh // 2))

    # Fallback dla wycinków przeskalowanych przez segmentator: dopasowanie do pasm atramentu
    if l_idx < len(ink_bands):
        bx_band, by_band, bw_band, bh_band = ink_bands[l_idx]
        sx_line = bw_band / max(lw, 1)
        sy_line = bh_band / max(lh, 1)
        return line_img, bx_band, by_band, sx_line, sy_line, max(search_y, by_band + max(1, bh_band // 2))

    est_line_h = proc_h / max(total_lines, 1)
    ly = int(round(l_idx * est_line_h))
    return line_img, 0, ly, 1.0, 1.0, max(search_y, ly)


def _clean_image_with_preprocessor(img_gray: np.ndarray, preprocessor: ImagePreprocessor) -> np.ndarray:
    """ Wspólne czyszczenie obrazu metodami ImagePreprocessor bez zmiany geometrii (bez correct_skew). """
    img = preprocessor.enhance_contrast_kmeans(img_gray)
    img = preprocessor.remove_shadows(img)
    img = preprocessor.inpaint_line_removal(img)
    img = preprocessor.apply_unsharp_mask(img)
    binary = preprocessor.smart_binarization(img)

    # Ujednolicenie polaryzacji (smart_binarization zwraca czarne tło dla Sauvoli i białe dla K-Means)
    if float(np.mean(binary)) < 127.0:
        binary = np.asarray(cv.bitwise_not(binary))

    binary_inv = np.asarray(cv.bitwise_not(binary))
    binary_inv = preprocessor.standardize_ink_thickness(binary_inv, target_thickness=3)
    binary_inv = preprocessor.area_filter(binary_inv, min_area_fallback=3)
    return np.asarray(cv.bitwise_not(binary_inv), dtype=np.uint8)


def _clean_raw_crop_with_preprocessor(crop: np.ndarray, preprocessor: Optional[ImagePreprocessor] = None) -> np.ndarray:
    """ Czyści surowy wycinek z MinIO wspólnym potokiem ImagePreprocessor oraz koryguje pochylenie pisma. """
    prep = preprocessor if preprocessor is not None else ImagePreprocessor()
    clean_word = _clean_image_with_preprocessor(crop, prep)
    return prep.deslant(clean_word)


def _build_word_tensors(word_img: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """ Buduje tensory 3D [1, 64, new_w] dla CRNN i CapsNet z marginesem ochronnym z Preprocessing.py. """
    padded_word = np.asarray(ImagePreprocessor.add_visual_padding(word_img, padding=4), dtype=np.uint8)
    ph, pw = int(padded_word.shape[0]), int(padded_word.shape[1])
    new_w = max(16, int(pw * (64.0 / max(ph, 1))))

    resized = np.asarray(cv.resize(padded_word, (new_w, 64), interpolation=cv.INTER_AREA), dtype=np.uint8)

    # CRNN: czarny atrament na białym tle w zakresie [-1, 1] z zachowaniem antyaliasingu po skalowaniu
    t_crnn = (torch.from_numpy(resized).float().unsqueeze(0) / 255.0 - 0.5) / 0.5

    # CapsNet: jasny atrament na ciemnym tle w zakresie [-1, 1] (grubość 3px zapewniona wcześniej w potoku)
    caps_inv = np.asarray(cv.bitwise_not(resized), dtype=np.uint8)
    t_caps = (torch.from_numpy(caps_inv).float().unsqueeze(0) / 255.0 - 0.5) / 0.5

    return t_crnn, t_caps


@celery_app.task(name="worker.process_document")
def process_document_worker(
    task_id: str,
    object_name: str,
    user_id: str,
    language: str = "pl"
) -> None:
    """ Główne zadanie Celery przetwarzające dokument. """
    global inference_pipe

    pipe = inference_pipe
    if pipe is None or pipe.preprocessor is None:
        redis_client.set(f"task:{task_id}:status", "FAILED")
        tqdm.write('Błąd Workera: Pipeline nie jest gotowy.')
        return

    # Aktywacja profilu językowego oraz spersonalizowanych wag użytkownika (LoRA + CRNN + CapsNet)
    _apply_user_models(pipe, user_id, language)

    try:
        # Pobranie pliku z MinIO i bezpieczne zwolnienie połączenia HTTP
        response = minio_client.get_object("htr-bucket", object_name)
        try:
            img_bytes = response.read()
        finally:
            response.close()
            response.release_conn()

        # Dekodowanie obrazu z bajtów i konwersja do formatu numpy
        img_array = np.frombuffer(img_bytes, np.uint8)
        decoded_img = cv.imdecode(img_array, cv.IMREAD_GRAYSCALE)
        if decoded_img is None or decoded_img.size == 0:
            raise ValueError(f"Nie udało się zdekodować obrazu z MinIO: {object_name}")
        raw_img = np.asarray(decoded_img)
        orig_h, orig_w = int(raw_img.shape[0]), int(raw_img.shape[1])

        # Wspólny potok ImagePreprocessor bez zmiany geometrii (zachowanie zgodności współrzędnych z surowym obrazem)
        preprocessor_instance = cast(ImagePreprocessor, cast(Any, pipe.preprocessor))
        processed = _clean_image_with_preprocessor(raw_img, preprocessor_instance)
        if processed.size == 0:
            raise ValueError(f"Preprocesor zwrócił pusty obraz dla: {object_name}")

        proc_h, proc_w = int(processed.shape[0]), int(processed.shape[1])
        scale_x = orig_w / max(proc_w, 1)
        scale_y = orig_h / max(proc_h, 1)

        # Segmentacja linii i słów
        line_seg = PageToLineSegmentor()
        word_seg = LineToWordSegmentor()
        lines = line_seg.extract_lines(processed)
        ink_bands = _extract_ink_line_bands(processed)
        search_y = 0

        # Wsadowe przetwarzanie słów w ramach każdej linii (zachowanie ciągłości kontekstu ByT5)
        words_data: List[Dict[str, Any]] = []
        for l_idx, line_item in enumerate(lines):
            line_img, lx, ly, sx_line, sy_line, search_y = _unwrap_line_item(
                line_item, processed, search_y, ink_bands, l_idx, len(lines)
            )
            if line_img.ndim < 2 or line_img.size == 0:
                continue

            word_crops = word_seg.extract_atomic_crops(line_img)
            tensors_crnn: List[torch.Tensor] = []
            tensors_caps: List[torch.Tensor] = []
            word_boxes: List[List[int]] = []

            for (crop, (bx, by, bw, bh)) in word_crops:
                crop_arr = np.asarray(crop)
                h, w = int(crop_arr.shape[0]), int(crop_arr.shape[1])
                if h < 2 or w < 2:
                    continue

                bx, by, bw, bh = int(bx), int(by), int(bw), int(bh)
                page_x = lx + (bx * sx_line)
                page_y = ly + (by * sy_line)
                page_w = bw * sx_line
                page_h = bh * sy_line

                abs_x = max(0, min(int(round(page_x * scale_x)), orig_w - 1))
                abs_y = max(0, min(int(round(page_y * scale_y)), orig_h - 1))
                abs_w = max(1, min(int(round(page_w * scale_x)), orig_w - abs_x))
                abs_h = max(1, min(int(round(page_h * scale_y)), orig_h - abs_y))

                deslanted_crop = np.asarray(preprocessor_instance.deslant(crop_arr), dtype=np.uint8)
                t_crnn, t_caps = _build_word_tensors(deslanted_crop)
                tensors_crnn.append(t_crnn)
                tensors_caps.append(t_caps)
                word_boxes.append([abs_x, abs_y, abs_w, abs_h])

            if not tensors_crnn:
                continue

            with torch.no_grad():
                res_list = pipe.predict_batch(tensors_crnn, tensors_caps)
            del tensors_crnn, tensors_caps

            for box_coords, r in zip(word_boxes, res_list):
                raw_mask = r.get('uncertainty_mask', [])
                rel_zones = [
                    {'x': float(i * (1.0 / len(raw_mask))), 'w': float(1.0 / len(raw_mask))}
                    for i, val in enumerate(raw_mask) if val > 0
                ] if raw_mask else []

                unique_word_id = f"word_{task_id}_{l_idx}_{uuid.uuid4().hex[:6]}"
                words_data.append({
                    "word_id": unique_word_id,
                    "box": box_coords,
                    "final_result": str(r.get('final_result', "")),
                    "crnn_result": str(r.get('crnn_result', "")),
                    "capsnet_result": str(r.get('capsnet_result', "")),
                    "confidence": float(r.get('hybrid_confidence', 0.0)),
                    "uncertainty_mask": [int(m) for m in raw_mask],
                    "uncertain_zones": rel_zones,
                    "routed_to_capsnet": bool(r.get('routed_to_capsnet', False)),
                    "caps_routed_count": int(r.get('caps_routed_count', 0)),
                    "caps_changed_count": int(r.get('caps_changed_count', 0)),
                    "caps_forced_lc_count": int(r.get('caps_forced_lc_count', 0)),
                    "uncertainty_source": str(r.get('uncertainty_source', 'none')),
                    "uncertainty_sources": [str(s) for s in r.get('uncertainty_sources', [])],
                    "audit_trail": r.get('audit_trail', [])
                })

        # Tworzymy finalny wynik w formacie JSON wraz ze statystykami CapsNet dla strony
        final_result = {
            "document_id": object_name,
            "words": words_data,
            "capsnet_metrics": {
                "routed_words": sum(1 for w in words_data if w["routed_to_capsnet"]),
                "total_words": len(words_data),
                "caps_changed_count": sum(w["caps_changed_count"] for w in words_data),
                "caps_forced_lc_count": sum(w["caps_forced_lc_count"] for w in words_data),
            }
        }
        result_json = json.dumps(final_result)

        # Zapis do Redisa
        redis_client.set(f"task:{task_id}:result", result_json)
        redis_client.set(f"task:{task_id}:status", "SUCCESS")

        # Zapis do bazy danych MongoDB
        db.prediction_history.insert_one({
            "task_id": task_id,
            "user_id": user_id,
            "timestamp": datetime.now(timezone.utc),
            "data": final_result
        })

        # Publikacja wiadomości przez Pub/Sub, żeby FastAPI kontynuowało pracę
        ws_message = json.dumps({"status": "SUCCESS", "result": final_result})
        redis_client.publish(f"channel:{task_id}", ws_message)

    except Exception as e:
        redis_client.set(f"task:{task_id}:status", "FAILED")

        # W razie błędu też informujemy UI, żeby nie czekało w nieskończoność
        redis_client.publish(f"channel:{task_id}", json.dumps({"status": "FAILED", "error": str(e)}))
        tqdm.write(f'Błąd Workera: {str(e)}')
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _create_onnx_session(onnx_path: str):
    """ Tworzy sesję ONNX Runtime z priorytetem CUDA dla danego pliku modelu. """
    if not onnx_path or not os.path.exists(onnx_path):
        return None
    try:
        import onnxruntime as ort
    except ImportError as e:
        tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Brak zainstalowanej biblioteki onnxruntime: {e}")
        return None

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
    try:
        return ort.InferenceSession(onnx_path, providers=providers)
    except FileNotFoundError as e:
        tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Nie znaleziono pliku modelu ONNX ({onnx_path}): {e}")
        return None
    except PermissionError as e:
        tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Brak uprawnień odczytu pliku ONNX ({onnx_path}): {e}")
        return None
    except OSError as e:
        tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Błąd wejścia/wyjścia podczas ładowania ONNX ({onnx_path}): {e}")
        return None
    except (RuntimeError, ValueError, MemoryError) as e:
        tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Błąd inicjalizacji grafu lub pamięci ONNX ({onnx_path}): {e}")
        if device.type == "cuda":
            try:
                tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Próba awaryjnego uruchomienia ONNX na CPU ({onnx_path}).")
                return ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            except Exception as cpu_e:
                tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Fallback ONNX na CPU nie powiódł się ({onnx_path}): {cpu_e}")
        return None
    except Exception as e:
        tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Nieoczekiwany błąd ładowania ONNX ({onnx_path}): {e}")
        return None


def _apply_user_models(pipe: CRNNInferencePipeline, user_id: str, language: str, force_reload: bool = False) -> None:
    """ Ładuje spersonalizowane wagi użytkownika (CRNN INT8, CapsNet FP16, ByT5/LoRA FP16) lub wagi bazowe. """
    raw_name = os.path.basename(str(user_id).strip())
    safe_user_id = "default_user" if raw_name in ("", ".", "..") else raw_name

    if pipe.transformer is not None:
        pipe.transformer.language = language
        if hasattr(pipe.transformer, "set_user_expert"):
            pipe.transformer.set_user_expert(safe_user_id)

    active_user = getattr(pipe, "_active_user_id", None)
    if active_user == safe_user_id and not force_reload:
        return

    user_ckpt_dir = os.path.join(HTR_DATA_DIR, safe_user_id, "checkpoints")
    user_crnn_path = os.path.join(user_ckpt_dir, "WordLevelResNetCRNN.pth")
    user_onnx_path = os.path.join(user_ckpt_dir, "WordLevelResNetCRNN_int8.onnx")
    base_onnx_path = CRNN_PATH.replace(".pth", "_int8.onnx")

    user_caps_fp16_pth = os.path.join(user_ckpt_dir, "CharLevelCapsNet_fp16.pth")
    user_caps_fp16_onnx = os.path.join(user_ckpt_dir, "CharLevelCapsNet_fp16.onnx")
    user_caps_path = os.path.join(user_ckpt_dir, "CharLevelCapsNet.pth")
    base_caps_fp16_pth = CAPS_PATH.replace(".pth", "_fp16.pth")
    base_caps_fp16_onnx = CAPS_PATH.replace(".pth", "_fp16.onnx")
    user_lora_fp16_dir = os.path.join(user_ckpt_dir, "byt5_lora_fp16")

    # Aktualizacja wag CRNN oraz sesji ONNX INT8
    if os.path.exists(user_crnn_path):
        u_ckpt = torch.load(user_crnn_path, map_location=device, weights_only=False)
        u_state = u_ckpt.get("model_state", u_ckpt) if isinstance(u_ckpt, dict) else u_ckpt
        pipe.model.load_state_dict(u_state, strict=False)
        pipe.model.eval()
        pipe.onnx_path = user_onnx_path
        pipe.ort_session = _create_onnx_session(user_onnx_path)
    else:
        if active_user is not None and os.path.exists(CRNN_PATH):
            base_ckpt = torch.load(CRNN_PATH, map_location=device, weights_only=False)
            base_state = base_ckpt.get("model_state", base_ckpt) if isinstance(base_ckpt, dict) else base_ckpt
            pipe.model.load_state_dict(base_state, strict=False)
            pipe.model.eval()
        pipe.onnx_path = base_onnx_path
        if active_user is not None or getattr(pipe, "ort_session", None) is None:
            pipe.ort_session = _create_onnx_session(base_onnx_path)

    # Aktualizacja wag CapsNet oraz przełączenie wyłącznie do FP16 na GPU
    caps_modules = []
    if getattr(pipe, "capsnet", None) is not None:
        caps_modules.append(pipe.capsnet)
    if getattr(pipe, "refiner", None) is not None and getattr(pipe.refiner, "capsnet", None) is not None:
        if pipe.refiner.capsnet not in caps_modules:
            caps_modules.append(pipe.refiner.capsnet)

    user_caps_candidates = (user_caps_fp16_pth, user_caps_path)
    base_caps_candidates = (base_caps_fp16_pth, CAPS_PATH) if active_user is not None else ()
    caps_load_path = next(
        (p for p in (*user_caps_candidates, *base_caps_candidates) if os.path.exists(p)),
        None
    )

    if caps_modules:
        loaded_caps_state = None
        if caps_load_path is not None:
            uc_ckpt = torch.load(caps_load_path, map_location=device, weights_only=False)
            loaded_caps_state = uc_ckpt.get("model_state", uc_ckpt) if isinstance(uc_ckpt, dict) else uc_ckpt

        for caps_mod in caps_modules:
            if loaded_caps_state is not None:
                caps_mod.load_state_dict(loaded_caps_state, strict=False)
            caps_mod.to(device)
            if device.type == "cuda":
                caps_mod.half()
            else:
                caps_mod.float()
            caps_mod.eval()

    resolved_caps_onnx = (
        user_caps_fp16_onnx if os.path.exists(user_caps_fp16_onnx)
        else (base_caps_fp16_onnx if os.path.exists(base_caps_fp16_onnx) else None)
    )
    pipe.caps_onnx_path = resolved_caps_onnx
    pipe.caps_ort_session = _create_onnx_session(resolved_caps_onnx) if resolved_caps_onnx else None

    # Przełączenie ByT5 oraz adaptera LoRA użytkownika do FP16 na GPU
    if pipe.transformer is not None and getattr(pipe.transformer, "model", None) is not None:
        t_model = pipe.transformer.model
        peft_cfg = getattr(t_model, "peft_config", {})
        if os.path.isdir(user_lora_fp16_dir) and hasattr(t_model, "load_adapter"):
            try:
                adapter_name = f"user_{safe_user_id}"
                if force_reload and adapter_name in peft_cfg and hasattr(t_model, "delete_adapter"):
                    t_model.delete_adapter(adapter_name)
                if adapter_name not in getattr(t_model, "peft_config", {}):
                    t_model.load_adapter(user_lora_fp16_dir, adapter_name=adapter_name)
                if hasattr(t_model, "set_adapter"):
                    t_model.set_adapter(adapter_name)
            except Exception as lora_err:
                tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Ostrzeżenie ładowania LoRA FP16 ({safe_user_id}): {lora_err}")
        elif "default" in peft_cfg and hasattr(t_model, "set_adapter"):
            t_model.set_adapter("default")

        t_model.to(device)
        if device.type == "cuda":
            t_model.half()
        else:
            t_model.float()
        t_model.eval()

    setattr(pipe, "_active_user_id", safe_user_id)


@celery_app.task(name="worker.reevaluate_box")
def reevaluate_box_worker(
    document_id: str,
    box: List[int],
    language: str = "pl",
    user_id: str = "default_user"
) -> Dict[str, Any]:
    """ Ponowna inferencja pojedynczego wycinka po scaleniu lub podziale ramki w UI. """
    global inference_pipe

    pipe = inference_pipe
    if pipe is None:
        raise RuntimeError("Pipeline inferencyjny Workera nie jest zainicjalizowany.")

    _apply_user_models(pipe, user_id, language)

    try:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("Nieprawidłowy format współrzędnych ramki (oczekiwano 4 wartości).")

        response = minio_client.get_object("htr-bucket", document_id)
        try:
            img_bytes = response.read()
        finally:
            response.close()
            response.release_conn()

        decoded_img = cv.imdecode(np.frombuffer(img_bytes, np.uint8), cv.IMREAD_GRAYSCALE)
        if decoded_img is None or decoded_img.size == 0:
            raise ValueError(f"Nie udało się zdekodować obrazu: {document_id}")

        # Wyznaczenie współrzędnych wycinka w granicach obrazu
        bx, by, bw, bh = [int(v) for v in box]
        h_img, w_img = decoded_img.shape[:2]
        x1, y1 = max(0, min(bx, w_img)), max(0, min(by, h_img))
        x2, y2 = max(x1, min(bx + bw, w_img)), max(y1, min(by + bh, h_img))
        crop = decoded_img[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError("Pusty wycinek obrazu dla podanych współrzędnych.")

        # Wspólny potok ImagePreprocessor i przygotowanie tensorów dla CRNN i CapsNet
        preprocessor_instance = cast(ImagePreprocessor, cast(Any, pipe.preprocessor)) if pipe.preprocessor is not None else None
        t_crnn, t_caps = _build_word_tensors(_clean_raw_crop_with_preprocessor(crop, preprocessor_instance))

        with torch.no_grad():
            res_list = pipe.predict_batch([t_crnn], [t_caps])
        del t_crnn, t_caps

        # Ponieważ przewidujemy tylko jeden wycinek, bierzemy pierwszy wynik
        r = res_list[0] if res_list else {}
        raw_mask = r.get("uncertainty_mask", [])
        step = (1.0 / len(raw_mask)) if raw_mask else 0.0
        rel_zones = [{"x": float(i * step), "w": float(step)} for i, val in enumerate(raw_mask) if val > 0]

        return {
            "word_id": f"reeval_{uuid.uuid4().hex[:8]}",
            "crnn_result": str(r.get("crnn_result", "")),
            "capsnet_result": str(r.get("capsnet_result", "")),
            "final_result": str(r.get("final_result", "")),
            "confidence": float(r.get("hybrid_confidence", 0.0)),
            "uncertainty_mask": [int(m) for m in raw_mask],
            "uncertain_zones": rel_zones,
            "routed_to_capsnet": bool(r.get("routed_to_capsnet", False)),
            "caps_routed_count": int(r.get("caps_routed_count", 0)),
            "caps_changed_count": int(r.get("caps_changed_count", 0)),
            "caps_forced_lc_count": int(r.get("caps_forced_lc_count", 0)),
            "uncertainty_source": str(r.get("uncertainty_source", "none")),
            "uncertainty_sources": [str(s) for s in r.get("uncertainty_sources", [])],
            "audit_trail": r.get("audit_trail", [])
        }
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@celery_app.task(name="worker.run_adaptation")
def run_adaptation_worker(user_id: str, language: str = "pl") -> Dict[str, Any]:
    """ Wykonuje asynchroniczną adaptację kaskady HTR i wspólny eksport (CRNN INT8, CapsNet FP16, ByT5/LoRA FP16). """
    global inference_pipe
    import inspect

    raw_name = os.path.basename(str(user_id).strip())
    safe_user_id = "default_user" if raw_name in ("", ".", "..") else raw_name

    try:
        pipe = inference_pipe
        if pipe is None:
            tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Adaptacja przerwana: brak aktywnego pipeline'u.")
            return {"status": "failed", "reason": "pipeline_not_ready"}

        # Załadowanie dotychczasowych wag użytkownika przed inkrementalnym douczaniem
        _apply_user_models(pipe, safe_user_id, language, force_reload=True)

        corrections = list(db.user_corrections.find({
            "user_id": safe_user_id,
            "used_for_training": False
        }))

        if not corrections:
            tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Brak nowych poprawek do adaptacji dla {safe_user_id}.")
            return {"status": "no_data", "trained_samples": 0}

        # Odtworzenie oryginalnych predykcji modeli oraz kontekstu poprzedniego słowa z prediction_history
        doc_ids = list({c.get("document_id") for c in corrections if c.get("document_id")})
        word_history_map: Dict[str, Dict[str, str]] = {}
        if doc_ids:
            for hist_doc in db.prediction_history.find({"data.document_id": {"$in": doc_ids}}):
                prev_word = ""
                for w_entry in hist_doc.get("data", {}).get("words", []):
                    w_id = w_entry.get("word_id")
                    if w_id:
                        word_history_map[w_id] = {
                            "crnn_result": str(w_entry.get("crnn_result", "")),
                            "capsnet_result": str(w_entry.get("capsnet_result", "")),
                            "prev_context": prev_word
                        }
                    final_w = str(w_entry.get("final_result", "")).strip()
                    if final_w:
                        prev_word = final_w[-50:]

        crops = []
        metadatas = []
        processed_ids = []

        for corr in corrections:
            img_path = corr.get("image_path")
            gt_text = (corr.get("ground_truth") or "").strip()
            if not img_path or not gt_text or not os.path.exists(img_path):
                continue

            crop_img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
            if crop_img is None or crop_img.size == 0:
                continue

            hist_info = word_history_map.get(corr.get("word_id", ""), {})
            orig_crnn = hist_info.get("crnn_result") or corr.get("original_text", "")
            orig_caps = hist_info.get("capsnet_result") or orig_crnn

            crops.append((crop_img, (0, 0, crop_img.shape[1], crop_img.shape[0])))
            metadatas.append({
                "crnn_result": orig_crnn,
                "capsnet_result": orig_caps,
                "final_result": gt_text,
                "prev_context": hist_info.get("prev_context", "")
            })
            processed_ids.append(corr["_id"])

        if not crops:
            return {"status": "no_valid_crops", "trained_samples": 0}

        al_manager = None
        try:
            # Dopiero tu import, żeby w przypadku braku Refinement.HybridBayesianActiveLearning nie blokować całego Workera
            from Refinement.HybridBayesianActiveLearning import ActiveLearningManager
            al_params = inspect.signature(ActiveLearningManager.__init__).parameters
            al_kwargs: Dict[str, Any] = {}
            if "user_id" in al_params:
                al_kwargs["user_id"] = safe_user_id
            if "base_dir" in al_params:
                al_kwargs["base_dir"] = OUTPUT_ROOT
            elif "checkpoint_dir" in al_params:
                al_kwargs["checkpoint_dir"] = CHECKPOINT_DIR
            al_manager = ActiveLearningManager(**al_kwargs)
        except Exception as al_err:
            tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Ostrzeżenie ActiveLearningManager: {al_err}")

        # Przywrócenie pełnej precyzji FP32 przed aktualizacją gradientową (ochrona przed underflow w FP16)
        pipe.model.float()
        if getattr(pipe, "capsnet", None) is not None:
            pipe.capsnet.float()
        if getattr(pipe, "refiner", None) is not None and getattr(pipe.refiner, "capsnet", None) is not None:
            pipe.refiner.capsnet.float()
        if getattr(pipe, "transformer", None) is not None and getattr(pipe.transformer, "model", None) is not None:
            pipe.transformer.model.float()

        prev_threshold = getattr(pipe, "SAVE_THRESHOLD", 50)
        pipe.SAVE_THRESHOLD = 1
        try:
            pipe._perform_online_learning({"crops": crops, "metadatas": metadatas}, al_manager)
        finally:
            pipe.SAVE_THRESHOLD = prev_threshold

        # Trwały zapis bazowych checkpointów FP32 oraz wspólny eksport (CRNN INT8, CapsNet FP16, ByT5/LoRA FP16)
        user_ckpt_dir = os.path.join(HTR_DATA_DIR, safe_user_id, "checkpoints")
        os.makedirs(user_ckpt_dir, exist_ok=True)
        torch.save({"model_state": pipe.model.state_dict()}, os.path.join(user_ckpt_dir, "WordLevelResNetCRNN.pth"))

        caps_to_save = (
            pipe.refiner.capsnet
            if (getattr(pipe, "refiner", None) is not None and getattr(pipe.refiner, "capsnet", None) is not None)
            else getattr(pipe, "capsnet", None)
        )
        if caps_to_save is not None:
            torch.save({"model_state": caps_to_save.state_dict()}, os.path.join(user_ckpt_dir, "CharLevelCapsNet.pth"))

        if hasattr(pipe, "export_and_quantize_to_onnx"):
            prev_pipe_caps = getattr(pipe, "capsnet", None)
            if prev_pipe_caps is None and caps_to_save is not None:
                pipe.capsnet = caps_to_save
            try:
                pipe.export_and_quantize_to_onnx(output_dir=user_ckpt_dir)
            finally:
                if prev_pipe_caps is None:
                    pipe.capsnet = None

        if al_manager is not None and hasattr(al_manager, "sync_onnx_weights"):
            try:
                al_manager.sync_onnx_weights()
            except Exception as onnx_err:
                tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] Ostrzeżenie synchronizacji ONNX: {onnx_err}")

        # Przeładowanie świeżo wyeksportowanych wag CRNN INT8, CapsNet FP16 i ByT5/LoRA FP16 do aktywnej sesji
        _apply_user_models(pipe, safe_user_id, language, force_reload=True)

        if processed_ids:
            db.user_corrections.update_many(
                {"_id": {"$in": processed_ids}},
                {"$set": {"used_for_training": True, "trained_at": datetime.now(timezone.utc)}}
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {"status": "completed", "trained_samples": len(processed_ids)}
    finally:
        redis_client.delete(f"user:{safe_user_id}:is_adapting")
        if safe_user_id != user_id:
            redis_client.delete(f"user:{user_id}:is_adapting")
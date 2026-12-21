from pymongo.errors import ConfigurationError, ConnectionFailure, OperationFailure, PyMongoError
from tqdm import tqdm
import os
import shutil
from dotenv import load_dotenv
import cv2 as cv
import time
import torch
import numpy as np
from datetime import datetime, timezone
from pymongo import MongoClient
from pymongo.collection import Collection
import torch.onnx
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as tran
from scipy.ndimage import gaussian_filter, map_coordinates
from onnxruntime.quantization import quantize_dynamic, QuantType

def now():
    return datetime.now().strftime("%H:%M:%S")


class UserCorrectionDataset(torch.utils.data.Dataset):
    """ Lekki dataset specjalnie do obsługi krotek (ścieżka, etykieta) z Active Learningu. """
    def __init__(self, samples_list, transform):
        self.samples = samples_list
        self.transform = transform
        self.TARGET_HEIGHT = 64
        self.MAX_WIDTH = 512

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data_source, label = self.samples[idx]
        
        # Ścieżka z MongoDB albo gotowa macierz z pliku .npz
        if isinstance(data_source, str):
            img = cv.imread(data_source, cv.IMREAD_GRAYSCALE)
            path = data_source
        else:
            img = data_source
            path = "base_dataset_sample" # Sztuczna ścieżka, żeby reszta kodu się nie psuła
            
        if img is None: return None

        if np.mean(img) < 127:
            img = cv.bitwise_not(img)

        h_orig, w_orig = img.shape
        if h_orig == 0 or w_orig == 0: return None

        length = len(label)
        category = 'short' if length < 5 else ('medium' if length < 9 else 'long')

        scale = self.TARGET_HEIGHT / h_orig
        new_w = int(w_orig * scale)
        new_h = self.TARGET_HEIGHT

        if new_w > self.MAX_WIDTH:
            scale = self.MAX_WIDTH / w_orig
            new_w = self.MAX_WIDTH
            new_h = int(h_orig * scale)

        new_w = max(8, new_w)
        new_h = max(8, new_h)
        img_resized = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)

        # Zmuszamy lintera do zrozumienia, że to jest macierz ndarray
        final_img: np.ndarray = np.full((self.TARGET_HEIGHT, new_w), 255, dtype=np.uint8)
        y_offset = max(0, (self.TARGET_HEIGHT - new_h) // 2)

        # Teraz linter bez problemu zaakceptuje przypisanie do wycinka
        final_img[y_offset: y_offset + new_h, :] = img_resized

        augmented = self.transform(image=final_img)
        return augmented['image'], label, category, path


class ElasticTransform(object):
    """ Nieliniowe wyginanie obrazu symulujące ruchy ręki. """
    def __init__(self, alpha=35, sigma=5):
        self.alpha = alpha
        self.sigma = sigma

    def __call__(self, tensor):
        image = tensor.cpu().detach().numpy().squeeze()
        shape = image.shape

        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), self.sigma) * self.alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), self.sigma) * self.alpha

        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

        distorted = map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)
        return torch.from_numpy(distorted).unsqueeze(0)


class FeedbackAugmentor:
    """ Zwraca zdeformowany obraz, symulując możliwe różnice w pismie odręcznym. """
    def __init__(self):
        self.elastic = ElasticTransform(alpha=30, sigma=5)  # wyginanie tekstu
        self.standard_aug = tran.Compose([
            tran.RandomApply([tran.RandomRotation(degrees=3)], p=0.5),
            tran.RandomApply([tran.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.3),
        ])

    def generate_variations(self, image_tensor, num_variations=5):
        variations = [image_tensor]
        for _ in range(num_variations):
            # Najpierw nieliniowe wygięcie
            aug_img = self.elastic(image_tensor.cpu())
            # Potem rotacja i szum
            aug_img = self.standard_aug(aug_img.to(image_tensor.device))
            noise = torch.randn_like(aug_img) * 0.015
            variations.append(aug_img + noise)
        return torch.cat(variations, dim=0)


class JointFeedbackFineTuner:
    """ Zaawansowany moduł dostrajający kaskadę HTR na żywo. Obsługuje jednoczesną optymalizację:
        1. CRNN (CTC Loss) - uczy się ogólnego wyglądu słów.
        2. CapsNet (Capsule Loss) - poprawia precyzję detekcji znak po znaku.
        3. Transformer ByT5 (Seq2Seq Loss) - adaptuje słownik i gramatykę do autora.
        Wykorzystuje akumulację gradientów, aby umożliwić trening na laptopach z małym VRAM. """
    def __init__(self, crnn_model, caps_model, transformer_model, encoder, device,
                 tokenizer=None, language="pl", accumulation_steps=16):
        self.crnn = crnn_model
        self.caps = caps_model
        self.transformer = transformer_model
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.device = device
        self.language = language
        self.accumulation_steps = accumulation_steps
        self.current_step = 0

        # Bardzo małe współczynniki uczenia
        self.opt_crnn = optim.Adam(self.crnn.parameters(), lr=1e-5)

        # Inicjalizacja optymalizatora dla CapsNet tylko jeśli model istnieje
        self.opt_caps = None
        if self.caps is not None:
            self.opt_caps = optim.Adam(self.caps.parameters(), lr=5e-7)

        # Tak samo przy Transformerze, w obu przypadkach zwykły Adam, bo LoRA jest już wbudowana w model
        self.opt_transformer = None
        if self.transformer is not None:
            trainable_params = [p for p in self.transformer.parameters() if p.requires_grad]
            if trainable_params:
                self.opt_transformer = optim.Adam(trainable_params, lr=1e-4)

        # Funkcja straty CTC dla CRNN (Margin Loss dla CapsNet i CrossEntropy dla Transformera są liczone w fine_tune_on_feedback)
        self.ctc_loss = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

        # Zerowanie gradientów na starcie
        self.opt_crnn.zero_grad()
        if self.opt_caps is not None:
            self.opt_caps.zero_grad()
        if self.opt_transformer is not None:
            self.opt_transformer.zero_grad()

    def fine_tune_on_feedback(self, images_batch, original_pred_text, corrected_text, segmentor, prev_context=""):
        """ Wykonuje krok uczenia na podstawie poprawki wprowadzonej przez użytkownika. """
        self.crnn.train()
        if self.caps is not None:
            self.caps.train()
        if self.transformer is not None:
            self.transformer.train()

        batch_size = images_batch.size(0)
        has_backward = False
        char_to_idx = getattr(self.encoder, "char_to_idx", getattr(self.encoder, "char_to_num", {}))

        # CRNN
        logits, features = self.crnn(images_batch.to(self.device), return_context=True)

        targets = [char_to_idx[c] for c in corrected_text if c in char_to_idx]
        if targets:
            target_tensor = torch.IntTensor(targets).to(self.device)
            target_lengths = torch.IntTensor([len(targets)] * batch_size).to(self.device)

            log_probs = logits.log_softmax(2)
            input_lengths = torch.IntTensor([log_probs.size(0)] * batch_size).to(self.device)

            l_crnn = self.ctc_loss(log_probs, target_tensor.repeat(batch_size), input_lengths, target_lengths)
            l_crnn = l_crnn / self.accumulation_steps

            if torch.isfinite(l_crnn):
                l_crnn.backward()
                has_backward = True

        # CapsNet
        if self.caps is not None and len(corrected_text) > 0:
            raw_arr = images_batch[0].squeeze().cpu().detach().numpy()
            if raw_arr.ndim == 3:
                raw_arr = raw_arr[0]

            if float(raw_arr.min()) < -1.0:
                img_01 = np.clip(raw_arr * 0.2259 + 0.8491, 0.0, 1.0)
            elif float(raw_arr.min()) < 0.0:
                img_01 = np.clip(raw_arr * 0.5 + 0.5, 0.0, 1.0)
            else:
                img_01 = np.clip(raw_arr / 255.0 if float(raw_arr.max()) > 1.0 else raw_arr, 0.0, 1.0)

            img_np = (img_01 * 255.0).astype(np.uint8)
            char_crops = segmentor.extract_atomic_crops(img_np)

            if len(char_crops) == len(corrected_text):
                with torch.no_grad():
                    frame_probs = logits.detach().softmax(2)[:, 0, :]

                caps_idx_to_char = getattr(self.caps, "idx_to_char", None)
                caps_char_to_idx = (
                    {v: k for k, v in caps_idx_to_char.items()}
                    if isinstance(caps_idx_to_char, dict)
                    else None
                )
                lang_id = 1 if str(self.language).lower().startswith("pl") else 0

                for i, crop_item in enumerate(char_crops):
                    crop_img = (
                        crop_item.get("image")
                        if isinstance(crop_item, dict)
                        else (crop_item[0] if isinstance(crop_item, (tuple, list)) else crop_item)
                    )
                    if crop_img is None or getattr(crop_img, "size", 0) == 0:
                        continue

                    ch = corrected_text[i]
                    ctc_idx = char_to_idx.get(ch)
                    if caps_char_to_idx is not None:
                        caps_idx = caps_char_to_idx.get(ch)
                    else:
                        caps_idx = (ctc_idx - 1) if (ctc_idx is not None and ctc_idx > 0) else None

                    if caps_idx is None or caps_idx < 0:
                        continue

                    crop_t = self._prepare_caps_crop(crop_img)

                    if ctc_idx is not None and ctc_idx != 0 and ctc_idx < frame_probs.size(1):
                        t_idx = int(torch.argmax(frame_probs[:, ctc_idx]).item())
                    else:
                        t_idx = int((i + 0.5) * features.size(0) / len(corrected_text))

                    t_idx = max(0, min(t_idx, features.size(0) - 1))
                    context_vec = features[t_idx, 0, :].unsqueeze(0).detach()

                    caps_kwargs = {"word_context": context_vec}
                    if hasattr(self.caps, "lang_emb"):
                        caps_kwargs["lang_id"] = torch.tensor([lang_id], dtype=torch.long, device=self.device)

                    caps_out = self.caps(crop_t, **caps_kwargs)
                    if isinstance(caps_out, dict):
                        norms = caps_out["norms"]
                    elif isinstance(caps_out, (tuple, list)):
                        norms = caps_out[0]
                    else:
                        norms = caps_out

                    if caps_idx >= norms.size(-1):
                        continue

                    target_one_hot = torch.eye(norms.size(-1), device=self.device)[caps_idx]
                    l_caps = torch.mean(torch.sum(
                        target_one_hot * torch.relu(0.9 - norms) ** 2
                        + 0.5 * (1.0 - target_one_hot) * torch.relu(norms - 0.1) ** 2,
                        dim=-1,
                    ))
                    l_caps = l_caps / (self.accumulation_steps * len(char_crops))

                    if torch.isfinite(l_caps):
                        l_caps.backward()
                        has_backward = True

        # Transformer
        if self.opt_transformer is not None and self.tokenizer is not None and corrected_text and corrected_text != original_pred_text:
            is_pl = str(self.language).lower().startswith("pl")
            lang_tag = "<pl>" if is_pl else "<en>"
            clean_ctx = (prev_context or "").replace("<pl>", "").replace("<en>", "").strip()
            full_ctx = f"{lang_tag} {clean_ctx}".strip()

            if is_pl:
                prompt = f"kontekst: {full_ctx} popraw ocr: {original_pred_text}"
            else:
                prompt = f"context: {full_ctx} fix ocr: {original_pred_text}"

            inputs = self.tokenizer(prompt, return_tensors="pt", max_length=384, truncation=True).to(self.device)
            labels = self.tokenizer(text_target=corrected_text, return_tensors="pt", max_length=256, truncation=True).input_ids.to(self.device)

            outputs = self.transformer(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, labels=labels)
            l_trans = outputs.loss / self.accumulation_steps

            if torch.isfinite(l_trans):
                l_trans.backward()
                has_backward = True

        # Aktualizacja wag po zebraniu pełnej paczki akumulacji
        if has_backward:
            self.current_step += 1
            if self.current_step % self.accumulation_steps == 0:
                self._apply_gradients()

    def _apply_gradients(self):
        """ Aplikuje skumulowane gradienty i czyści bufory. """
        torch.nn.utils.clip_grad_norm_(self.crnn.parameters(), 5.0)
        self.opt_crnn.step()
        self.opt_crnn.zero_grad()

        if self.opt_caps is not None:
            # W przypadku CapsNet przycinamy gradienty do 1.0, żeby uniknąć eksplozji gradientów
            torch.nn.utils.clip_grad_norm_(self.caps.parameters(), 1.0)
            self.opt_caps.step()
            self.opt_caps.zero_grad()

        if self.opt_transformer is not None:
            # W Transformerze przycinamy gradienty do 5.0, bo LoRA może mieć większe wagi
            torch.nn.utils.clip_grad_norm_(self.transformer.parameters(), 5.0)
            self.opt_transformer.step()
            self.opt_transformer.zero_grad()

    def finalize_session_learning(self):
        """ Wymusza aktualizację wag na koniec sesji, jeśli zostały jakieś resztki w buforze. """
        if self.current_step % self.accumulation_steps != 0:
            self._apply_gradients()
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Pętla zwrotna: Wagi zaktualizowane pomyślnie.")

    def save_fine_tuned_weights(self, al_manager):
        """ Zapisuje modele .pth, wersjonuje je oraz automatycznie kwantyzuje do INT8 ONNX. """
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Zapisywanie wag i kwantyzacja ONNX INT8 po douczeniu.")
        return al_manager.save_optimized_cascade(
            crnn=self.crnn,
            caps=self.caps,
            transformer=self.transformer,
            encoder=self.encoder
        )

    def _prepare_caps_crop(self, crop_img):
        """ Przygotowuje wycinek znaku w polaryzacji i normalizacji eMNIST (jasny atrament na ciemnym tle). """
        # Najpierw konwertujemy do skali szarości, odwracamy kolory, a następnie zmieniamy rozmiar do 64x64
        if crop_img.ndim == 3:
            crop_img = cv.cvtColor(crop_img, cv.COLOR_BGR2GRAY)
        if np.mean(crop_img) > 127:
            crop_img = 255 - crop_img
        if crop_img.shape != (64, 64):
            crop_img = cv.resize(crop_img, (64, 64), interpolation=cv.INTER_AREA)

        # Po wszystkim normalizujemy do zakresu [0, 1] i standaryzujemy zgodnie z eMNIST
        crop_t = torch.from_numpy(crop_img).float().unsqueeze(0).unsqueeze(0)
        crop_t = (crop_t / 255.0 - 0.1307) / 0.3081
        return crop_t.to(self.device)


class ActiveLearningManager:
    """ Zarządza procesem ciągłego uczenia i personalizacji modeli HTR. Odpowiada za komunikację z bazą MongoDB,
        zarządzanie ścieżkami do spersonalizowanych wag modeli (CRNN, CapsNet, Transformer) oraz przygotowywanie
        paczek treningowych opartych na mechanizmie Experience Replay. Wykorzystuje MC Dropout do oceny niepewności,
        filtrując tylko najtrudniejsze próbki do dotrenowania (zapobiegając zjawisku katastroficznego zapominania). """
    def __init__(self, user_id="default_user", storage_base="active_learning_data", language="pl"):
        self.user_id = user_id
        self.language = language

        # Ścieżki dyskowe do przechowywania samych plików graficznych
        self.user_path = os.path.join(storage_base, user_id)
        self.images_path = os.path.join(self.user_path, "retrain_images")
        os.makedirs(self.images_path, exist_ok=True)

        default_ckpt_base = (
            "/app/output_data/checkpoints"
            if os.path.exists("/app/output_data/checkpoints")
            else os.path.join("output_data", "checkpoints")
        )
        checkpoint_base = os.getenv("CHECKPOINT_BASE", default_ckpt_base)

        # Zdefiniowanie katalogu modeli dla danego użytkownika
        self.user_models_path = os.path.join(checkpoint_base, "users", user_id)
        os.makedirs(self.user_models_path, exist_ok=True)

        # Ścieżki dla profili użytkownika (zapisywane modele po Fine-Tuningu)
        self.model_path_crnn = os.path.join(checkpoint_base, "users", f"{user_id}_crnn.pth")
        self.model_path_caps = os.path.join(checkpoint_base, "users", f"{user_id}_caps.pth")
        self.model_path_trans = os.path.join(checkpoint_base, "users", f"{user_id}_trans.pth")

        # Ścieżki modeli bazowych (niezależne od systemu operacyjnego)
        crnn_best = os.path.join(checkpoint_base, "hwr", "best_cer_model.pth")
        crnn_legacy = os.path.join(checkpoint_base, "hwr", "WordLevelResNetCRNN.pth")
        self.base_paths = {
            "crnn": crnn_best if (os.path.exists(crnn_best) or not os.path.exists(crnn_legacy)) else crnn_legacy,
            "caps": os.path.join(checkpoint_base, "hcr", "CharLevelCapsNet.pth"),
            "trans": os.path.join(checkpoint_base, "transformer", "byt5_htr_refiner_final"),
        }

        os.makedirs(os.path.dirname(self.model_path_crnn), exist_ok=True)

        # Synchroniczne połączenie z bazą MongoDB
        try:
            load_dotenv()
            mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
            self.client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
            self.client.server_info()
            self.db = self.client["htr_database"]
            self.collection = self.db["user_corrections"]
        except (ConnectionFailure, OperationFailure) as e:
            tqdm.write(f'[{now()}] Błąd połączenia lub autoryzacji MongoDB: {e}')
            self.client = None
            self.db = None
            self.collection = None
        except (ConfigurationError, ValueError) as e:
            tqdm.write(f'[{now()}] Nieprawidłowy adres MONGO_URI: {e}')
            self.client = None
            self.db = None
            self.collection = None
        except (PyMongoError, OSError) as e:
            tqdm.write(f'[{now()}] Błąd krytyczny inicjalizacji MongoDB: {e}')
            self.client = None
            self.db = None
            self.collection = None

        # Lista na _id dokumentów przetwarzanych w bieżącej sesji treningowej
        self.processed_ids = []

    def get_model_paths(self, version=None, use_onnx=False):
        """ Zwraca ścieżki do modeli użytkownika (z obsługą skwantyzowanego ONNX) lub modeli bazowych. """
        paths = {}
        sub_dir = f"v_{version}" if version else "latest"
        version_path = os.path.join(self.user_models_path, sub_dir)

        # Sprawdzamy, dla każdego modelu, czy folder wersji istnieje, jeśli nie, używamy domyślnych ścieżek bazowych
        for m_type in ("crnn", "caps", "trans"):
            if m_type == "trans":
                u_path = os.path.join(version_path, "transformer")
                paths[m_type] = u_path if os.path.exists(u_path) else self.base_paths[m_type]
                continue

            # Dla CRNN i CapsNet sprawdzamy, czy istnieje wersja ONNX, jeśli użytkownik tego wymaga
            if use_onnx:
                u_int8 = os.path.join(version_path, f"{m_type}_int8.onnx")
                u_fp32 = os.path.join(version_path, f"{m_type}.onnx")
                if os.path.exists(u_int8):
                    paths[m_type] = u_int8
                elif os.path.exists(u_fp32):
                    paths[m_type] = u_fp32
                else:
                    base_int8 = self.base_paths[m_type].replace(".pth", "_int8.onnx")
                    paths[m_type] = base_int8 if os.path.exists(base_int8) else self.base_paths[m_type].replace(".pth", ".onnx")
            else:
                u_pth = os.path.join(version_path, f"{m_type}.pth")
                paths[m_type] = u_pth if os.path.exists(u_pth) else self.base_paths[m_type]

        return paths

    def capture_correction(self, word_img, user_correction, crnn_res, capsnet_res, final_res, prev_context="", language="pl"):
        """ Opcjonalna metoda do zapisu prosto z backendu (w razie potrzeby, choć API zapisuje to asynchronicznie) """
        if self.collection is None:
            return
        assert self.collection is not None

        coll = self.collection
        if coll is None: return

        is_error = final_res != user_correction

        if is_error:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            sample_id = f"{self.user_id}_{timestamp}"
            img_filename = f"{sample_id}.png"
            full_img_path = os.path.join(self.images_path, img_filename)

            cv.imwrite(full_img_path, word_img)

            document = {
                "user_id": self.user_id,
                "filename": img_filename,
                "image_path": full_img_path,
                "ground_truth": user_correction,
                "crnn_result": crnn_res,
                "crnn_capsnet_result": capsnet_res,
                "final_result": final_res,
                "prev_context": prev_context,
                "used_for_training": False,
                "created_at": datetime.now(timezone.utc)
            }

            try:
                coll: Collection = self.collection
                coll.insert_one(document)
                tqdm.write(f"Zapisano błędną próbkę dla {self.user_id}: oczekiwano '{user_correction}', model zwrócił '{final_res}'")
            except (ConnectionFailure, OperationFailure) as e:
                tqdm.write(f'[{now()}] Błąd połączenia lub operacji zapisu w MongoDB: {e}')
            except (PyMongoError, TypeError, ValueError) as e:
                tqdm.write(f'[{now()}] Błąd serializacji BSON lub sterownika MongoDB przy zapisie: {e}')

    def prepare_finetune_batch(self, min_samples=50):
        """ Sprawdza, czy zebrano wystarczająco dużo nowych danych. """
        if self.collection is None:
            return False
        assert self.collection is not None

        query = {"user_id": self.user_id, "used_for_training": False}

        coll: Collection = self.collection
        new_samples_count = coll.count_documents(query)

        if new_samples_count >= min_samples:
            tqdm.write(f'[{now()}] Gotowość do treningu! Zebrano {new_samples_count} nowych próbek dla {self.user_id}.')
            return True

        return False

    def mark_samples_as_trained(self):
        """ Oznacza próbki przetwarzane w obecnej sesji jako 'użyte w treningu'. """
        if self.collection is None or not self.processed_ids:
            return
        assert self.collection is not None

        try:
            coll: Collection = self.collection
            result = coll.update_many(
                {"_id": {"$in": self.processed_ids}},
                {"$set": {"used_for_training": True}}
            )
            tqdm.write(f'[{now()}] Oznaczono {result.modified_count} próbek jako wytrenowane dla {self.user_id}.')
            self.processed_ids = []
        except (ConnectionFailure, OperationFailure) as e:
            tqdm.write(f'[{now()}] Błąd połączenia lub aktualizacji dokumentów w MongoDB: {e}')
        except (PyMongoError, TypeError) as e:
            tqdm.write(f'[{now()}] Błąd sterownika PyMongo podczas oznaczania próbek: {e}')

    def get_training_data(self, model=None, transform=None, top_k=50, num_passes=10, uncertainty_threshold=0.01):
        """ Zwraca dane do dotrenowania pobrane z MongoDB. Filtruje błędy przez MC Dropout
            i wybiera 'top_k' najbardziej niepewnych próbek, co zapobiega zapominaniu (experience replay). """
        if self.collection is None:
            return []
        assert self.collection is not None

        # Zbieramy dokumenty, których użyjemy
        coll = self.collection
        if coll is None: return []

        query = {"user_id": self.user_id, "used_for_training": False}

        coll: Collection = self.collection
        cursor = coll.find(query)

        samples = []
        raw_documents = []

        for doc in cursor:
            img_path = doc.get("image_path")
            ground_truth = doc.get("ground_truth")

            if img_path and os.path.exists(img_path):
                samples.append((img_path, ground_truth))
                raw_documents.append(doc)
            else:
                tqdm.write(f'Brak pliku na dysku: {img_path}')

        # Jeśli brak modelu lub transformacji, lub mało próbek -> od razu zwracamy to co mamy
        if model is None or transform is None or len(samples) <= top_k:
            self.processed_ids.extend([doc["_id"] for doc in raw_documents])
            return samples

        # Aktywacja MC Dropout dla wyselekcjonowania najtrudniejszych próbek
        model.eval()
        for m in model.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

        device = next(model.parameters()).device
        uncertainties = []

        with torch.no_grad():
            for path, _ in samples:
                img = cv.imread(path, cv.IMREAD_GRAYSCALE)
                if img is None:
                    uncertainties.append(0.0)
                    continue

                # Normalizacja wymiarów pod przepuszczenie przez sieć
                h, w = img.shape
                new_w = max(8, int(w * (64.0 / h))) if h > 0 else 64
                img = cv.resize(img, (new_w, 64), interpolation=cv.INTER_AREA)

                # Formatowanie do Albumentations wymaga shape [H, W]
                augmented = transform(image=img)
                tensor_img = augmented['image'].unsqueeze(0).to(device)

                predictions = []
                for _ in range(num_passes):
                    output = model(tensor_img)
                    if isinstance(output, tuple): output = output[0]
                    predictions.append(output.unsqueeze(0))

                predictions = torch.cat(predictions, dim=0)
                probs = torch.softmax(predictions, dim=-1)
                variance = torch.var(probs, dim=0)
                uncertainties.append(torch.mean(variance).item())

        # Parowanie próbek z ich oceną trudności (niepewnością) i oryginalnym dokumentem bazy
        scored_samples = list(zip(samples, uncertainties, raw_documents))

        # Odrzucamy próbki, których model jest już pewien
        uncertain_samples = [item for item in scored_samples if item[1] > uncertainty_threshold]

        # Sortowanie po najwyższej niepewności (najtrudniejsze na początek)
        uncertain_samples.sort(key=lambda x: x[1], reverse=True)

        # Wybieramy top_k próbek
        final_selection = uncertain_samples[:top_k]

        # Zapisujemy ID wyselekcjonowanych dokumentów do oznaczenia po treningu
        self.processed_ids.extend([item[2]["_id"] for item in final_selection])

        return [item[0] for item in final_selection]

    def get_transformer_training_pairs(self):
        """ Zwraca pary tekstowe do douczania Transformera wraz z kontekstem i tagiem języka. """
        training_pairs = []
        if self.collection is None:
            return training_pairs

        query = {"user_id": self.user_id, "used_for_training": False}
        cursor = self.collection.find(query)

        for doc in cursor:
            # Pobieramy tekst źródłowy (wynik modelu) i tekst docelowy (poprawka użytkownika)
            source_text = doc.get('crnn_capsnet_result') or doc.get('crnn_result', "")
            target_text = doc.get('ground_truth', "")
            prev_context = doc.get('prev_context', "")

            if source_text and target_text and source_text != target_text:
                # Określamy język na podstawie dokumentu lub domyślnie ustawiamy na polski
                raw_lang = doc.get("language") or getattr(self, "language", "pl")
                is_pl = str(raw_lang).lower().startswith("pl")
                lang_tag = "<pl>" if is_pl else "<en>"
                clean_ctx = (prev_context or "").replace("<pl>", "").replace("<en>", "").strip()
                full_ctx = f"{lang_tag} {clean_ctx}".strip()

                if is_pl:
                    prompt = f"kontekst: {full_ctx} popraw ocr: {source_text}"
                else:
                    prompt = f"context: {full_ctx} fix ocr: {source_text}"

                training_pairs.append((prompt, target_text))

        return training_pairs

    def save_optimized_cascade(self, crnn, caps=None, transformer=None, encoder=None, transformer_dir=None):
        """ Zintegrowany zapis kaskady. Tworzy nową wersję w folderze użytkownika i synchronizuje ONNX. """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        version_dir = os.path.join(self.user_models_path, f"v_{timestamp}")
        os.makedirs(version_dir, exist_ok=True)

        try:
            # Zapis CRNN + CharList (niezbędne do poprawnego dekodowania)
            crnn_path = os.path.join(version_dir, "crnn.pth")
            char_list = getattr(encoder, "char_list", getattr(encoder, "chars", [])) if encoder is not None else []
            torch.save({
                'model_state': crnn.state_dict(),
                'char_list': char_list
            }, crnn_path)

            # Zapis CapsNet z metadanymi klas
            caps_path = os.path.join(version_dir, "caps.pth")
            if caps is not None:
                caps_ckpt = {'model_state': caps.state_dict()}
                if hasattr(caps, "num_classes"):
                    caps_ckpt['num_classes'] = int(caps.num_classes)
                if isinstance(getattr(caps, "idx_to_char", None), dict):
                    caps_ckpt['char_list'] = [caps.idx_to_char[i] for i in sorted(caps.idx_to_char)]
                torch.save(caps_ckpt, caps_path)

            # Zapis Transformera (bezpośrednio z obiektu lub skopiowanie katalogu z adaptacji)
            trans_dir = os.path.join(version_dir, "transformer")
            if transformer is not None:
                transformer.save_pretrained(trans_dir)
            elif transformer_dir is not None and os.path.exists(transformer_dir):
                shutil.copytree(transformer_dir, trans_dir, dirs_exist_ok=True)

            # Synchronizacja ONNX (dla szybkości przetwarzania)
            self.sync_onnx_weights(crnn, model_type="crnn", target_path=crnn_path.replace(".pth", ".onnx"))
            if caps is not None:
                self.sync_onnx_weights(caps, model_type="caps", target_path=caps_path.replace(".pth", ".onnx"))

            # Linkowanie jako 'latest'
            self._update_latest_link(version_dir)

            tqdm.write(f'[{now()}] AL_MANAGE: Zarchiwizowano kaskadę jako wersję v_{timestamp}')
            return True
        except (OSError, shutil.Error) as e:
            tqdm.write(f'[{now()}] Błąd zapisu dyskowego lub uprawnień w AL_MANAGE ({version_dir}): {e}')
            return False
        except RuntimeError as e:
            tqdm.write(f'[{now()}] Błąd środowiska PyTorch podczas serializacji wag w AL_MANAGE: {e}')
            return False
        except (AttributeError, TypeError, ValueError, KeyError) as e:
            tqdm.write(f'[{now()}] Nieprawidłowy obiekt modelu lub metadane klas w AL_MANAGE: {e}')
            return False
        except Exception as e:  # noqa: BLE001
            tqdm.write(f'[{now()}] Nieoczekiwany błąd krytyczny AL_MANAGE ({type(e).__name__}): {e}')
            return False
        
    def _update_latest_link(self, version_dir):
        """ Aktualizuje folder 'latest', kopiując do niego najnowsze wytrenowane modele. """
        latest_dir = os.path.join(self.user_models_path, "latest")
        os.makedirs(latest_dir, exist_ok=True)

        try:
            # Pobieramy listę wszystkich plików i folderów z nowej wersji
            for file_name in os.listdir(version_dir):
                src_file = os.path.join(version_dir, file_name)
                dst_path = os.path.join(latest_dir, file_name)

                if os.path.isfile(src_file):
                    shutil.copy2(src_file, dst_path)
                elif os.path.isdir(src_file):
                    if os.path.exists(dst_path):
                        shutil.rmtree(dst_path)
                    shutil.copytree(src_file, dst_path)

            tqdm.write(f"[{now()}] AL_MANAGE: Zaktualizowano folder 'latest' nową wersją z {os.path.basename(version_dir)}.")
        except (FileNotFoundError, PermissionError) as e:
            tqdm.write(f'[{now()}] Brak dostępu lub brakujący plik źródłowy przy aktualizacji latest: {e}')
        except (shutil.Error, OSError) as e:
            tqdm.write(f'[{now()}] Błąd kopiowania drzewa katalogów latest: {e}')

    def sync_onnx_weights(self, model_pytorch, model_type="crnn", target_path=None):
        """ Konwertuje wagi .pth na ONNX oraz wykonuje dynamiczną kwantyzację do INT8 dla CPU. """
        if target_path is None:
            version_dir = os.path.join(self.user_models_path, "latest")
            os.makedirs(version_dir, exist_ok=True)
            fp32_path = os.path.join(version_dir, f"{model_type}_temp_fp32.onnx")
            target_path = os.path.join(version_dir, f"{model_type}_int8.onnx")
        else:
            fp32_path = target_path.replace(".onnx", "_temp_fp32.onnx")
            target_path = target_path if target_path.endswith("_int8.onnx") else target_path.replace(".onnx", "_int8.onnx")

        original_device = next(model_pytorch.parameters()).device
        model_pytorch.eval()
        model_pytorch.to('cpu')

        has_lang_emb = hasattr(model_pytorch, "lang_emb")
        lang_val = 1 if str(self.language).lower().startswith("pl") else 0

        class _CapsOnnxWrapper(nn.Module):
            """ Wrapper dla CapsNet do eksportu ONNX z kontekstem słowa i językiem. """
            def __init__(self, caps_net, use_lang, default_lang):
                super().__init__()
                self.caps_net = caps_net
                self.use_lang = use_lang
                self.register_buffer("lang_tensor", torch.tensor([default_lang], dtype=torch.long))

            def forward(self, x, word_context):
                kwargs = {"word_context": word_context}
                if self.use_lang:
                    kwargs["lang_id"] = self.lang_tensor.expand(x.size(0))
                out = self.caps_net(x, **kwargs)
                if isinstance(out, dict):
                    norms = out.get("norms", out.get("probs"))
                    certainty = out.get("certainty", norms.max(dim=-1, keepdim=True).values)
                    return norms, certainty
                return out

        export_model = (
            _CapsOnnxWrapper(model_pytorch, has_lang_emb, lang_val).eval()
            if model_type == "caps"
            else model_pytorch
        )
        dummy_input = (
            (torch.randn(1, 1, 64, 64), torch.randn(1, 1024))
            if model_type == "caps"
            else torch.randn(1, 1, 64, 576)
        )
        input_names = ['input_images', 'word_context'] if model_type == "caps" else ['input_images']
        output_names = ['norms', 'certainty'] if model_type == "caps" else ['logits']
        dynamic_axes = (
            {
                'input_images': {0: 'batch_size'},
                'word_context': {0: 'batch_size'},
                'norms': {0: 'batch_size'},
                'certainty': {0: 'batch_size'},
            }
            if model_type == "caps"
            else {'input_images': {0: 'batch_size', 3: 'width'}, 'logits': {0: 'time_steps', 1: 'batch_size'}}
        )

        try:
            torch.onnx.export(
                export_model,
                dummy_input,
                fp32_path,
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
            )

            # Dla CapsNet ograniczamy kwantyzację do warstw liniowych, aby nie spłaszczyć norm kapsuł
            ops_to_quantize = ['MatMul', 'Gemm'] if model_type == "caps" else ['MatMul', 'Gemm', 'LSTM']

            quantize_dynamic(
                model_input=fp32_path,
                model_output=target_path,
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=ops_to_quantize,
            )

            tqdm.write(f'[{now()}] Zsynchronizowano i skwantyzowano model INT8: {target_path}')
        except RuntimeError as e:
            tqdm.write(f'[{now()}] Błąd eksportu grafu lub kwantyzacji ONNX ({model_type}): {e}')
        except (OSError, ValueError, TypeError) as e:
            tqdm.write(f'[{now()}] Błąd zapisu pliku lub nieprawidłowe parametry ONNX ({model_type}): {e}')
        finally:
            if os.path.exists(fp32_path):
                os.remove(fp32_path)
            model_pytorch.to(original_device)

    """ 3 konieczne metody kontekstowe do użycia z 'with' w celu automatycznego zamykania połączenia z MongoDB. """
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        if getattr(self, "client", None) is not None:
            self.client.close()
            self.client = None
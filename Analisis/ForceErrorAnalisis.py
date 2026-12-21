import os
import json
import time
import re
import numpy as np  # Required: 1.26.4
import torch
import albumentations as alb
from albumentations.pytorch import ToTensorV2
import cv2 as cv
from tqdm import tqdm
import difflib
import kenlm
from pyctcdecode import BeamSearchDecoderCTC, Alphabet, LanguageModel
from Analisis.HTRVocabulary import HTRVocabulary
from Models.ResNetCRNNWordRecognition import ResNetCRNN


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")) if os.path.basename(os.path.dirname(__file__)) in ("Analisis", "Analysis") else os.getcwd()
BASE_DIR = os.getenv("BASE_DIR", os.path.join(PROJECT_ROOT, "data"))
OUTPUT_ROOT = os.getenv("OUTPUT_DIR", os.path.join(PROJECT_ROOT, "output_data"))

CHECKPOINT_PATH = os.path.join(OUTPUT_ROOT, "checkpoints", "hwr", "WordLevelResNetCRNN.pth")
DATA_ROOT = os.path.join(BASE_DIR, "iam_words", "words_processed") if os.path.exists(os.path.join(BASE_DIR, "iam_words", "words_processed")) else os.path.join(BASE_DIR, "iam_words")
LM_PATH = os.path.join(OUTPUT_ROOT, "english_3gram.binary")
CAPSNET_DATA_DIR = os.path.join(OUTPUT_ROOT, "capsnet_hard_mining")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 568


def get_label_from_filename(filename):
    """ Ekstrakcja etykiety z nazwy pliku, dekodowanie specjalnych kodów znaków. """
    name = os.path.splitext(filename)[0]
    label = re.sub(r'_\d+$', '', name)
    mapping = {'#D': '.', '#C': ',', '#A': "'", '#E': '!', '#H': '-', '#B': '(', '#K': ')', '#S': ';', '#L': ':',
               '#Q': '?', '#F': '/', '#G': '"'}
    for code, char in mapping.items(): label = label.replace(code, char)
    return label


def get_crop(image_np, t_center, target_size=64, time_stride=4):
    """ Wycinanie wycinka obrazu wokół przewidywanego znaku. """
    h_orig, _ = image_np.shape

    # Dodajemy padding, aby uniknąć problemów na krawędziach
    pad = target_size // 2
    padded = cv.copyMakeBorder(image_np, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=255)

    # Obliczamy współrzędne wycinka
    pixel_x = int(t_center * time_stride) + pad
    center_y = (h_orig // 2) + pad

    # Upewniamy się, że wycinek mieści się w granicach obrazu
    x1 = max(0, min(pixel_x - target_size // 2, padded.shape[1] - target_size))
    y1 = max(0, min(center_y - target_size // 2, padded.shape[0] - target_size))
    crop = padded[y1:y1 + target_size, x1:x1 + target_size]
    return cv.resize(crop, (target_size, target_size)) if crop.shape != (target_size, target_size) else crop


def align_prediction_to_ground_truth(gt_text, pred_text):
    """ Dopasowuje przewidywany tekst do tekstu referencyjnego, zwracając wyrównane listy znaków. """
    matcher = difflib.SequenceMatcher(None, gt_text, pred_text)
    aligned_gt, aligned_pred = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            aligned_gt.extend(list(gt_text[i1:i2]));
            aligned_pred.extend(list(pred_text[j1:j2]))
        elif tag == 'replace':
            g_part, p_part = list(gt_text[i1:i2]), list(pred_text[j1:j2])
            max_l = max(len(g_part), len(p_part))
            aligned_gt.extend(g_part + ['[pusty]'] * (max_l - len(g_part)))
            aligned_pred.extend(p_part + ['[pusty]'] * (max_l - len(p_part)))
        elif tag in ('delete', 'insert'):
            max_l = max(i2 - i1, j2 - j1)
            aligned_gt.extend(list(gt_text[i1:i2]) + ['[pusty]'] * (max_l - (i2 - i1)))
            aligned_pred.extend(list(pred_text[j1:j2]) + ['[pusty]'] * (max_l - (j2 - j1)))
    return aligned_gt, aligned_pred


def force_error_analysis():
    """ Wymusza analizę błędów na całym zbiorze danych, generując plik JSON z danymi i wycinkami obrazów. """
    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Inicjalizacja eksportu awaryjnego.")

    if not os.path.exists(CHECKPOINT_PATH):
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Brak checkpointu: {CHECKPOINT_PATH}. Przerywam.")
        return

    # Wczytanie modelu i słownika znaków
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)

    if isinstance(ckpt, dict) and 'char_list' in ckpt:
        vocabulary = HTRVocabulary(characters=tuple(ckpt['char_list']))
    else:
        vocabulary = HTRVocabulary.default_polish_htr()

    # Inicjalizacja dekodera CTC z opcjonalnym modelem językowym KenLM
    lm = LanguageModel(kenlm.Model(LM_PATH), alpha=0.15, beta=0.1) if os.path.exists(LM_PATH) else None
    decoder = BeamSearchDecoderCTC(
        Alphabet([""] + list(vocabulary.characters), is_bpe=False),
        language_model=lm
    )

    # Wczytanie stanu modelu i przygotowanie modelu ResNetCRNN
    state_dict = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    in_channels = state_dict['cnn.0.weight'].shape[1] if 'cnn.0.weight' in state_dict else 1

    model = ResNetCRNN(vocabulary.num_classes, in_channels=in_channels).to(DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Przygotowanie listy plików do analizy
    all_files = sorted([os.path.join(r, f) for r, d, fs in os.walk(DATA_ROOT) for f in fs if f.endswith('.png')])
    val_files = all_files[int(0.9 * len(all_files)):]
    if not val_files:
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Brak plików .png w {DATA_ROOT}. Pomijam analizę.")
        return

    # Przygotowanie transformacji obrazu
    transform = alb.Compose([alb.Normalize(mean=(0.5,), std=(0.5,)), ToTensorV2()])

    # Inicjalizacja list do przechowywania wyników analizy
    char_true, char_pred = [], []
    os.makedirs(CAPSNET_DATA_DIR, exist_ok=True)

    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Analiza {len(val_files)} obrazów.")

    # Wykonanie analizy błędów na zbiorze walidacyjnym
    with torch.inference_mode():
        for f_path in tqdm(val_files):
            img_raw = cv.imread(f_path, cv.IMREAD_GRAYSCALE)
            if img_raw is None:
                continue

            # Sprawdzamy, czy obraz nie jest pusty
            h_o, w_o = img_raw.shape
            if h_o == 0 or w_o == 0:
                continue

            # Skaluje obraz do wysokości IMAGE_HEIGHT, zachowując proporcje, i ewentualnie dopełnia marginesem
            ratio = w_o / float(h_o)
            new_w = max(1, min(int(round(IMAGE_HEIGHT * ratio)), IMAGE_WIDTH))
            img_resized = cv.resize(img_raw, (new_w, IMAGE_HEIGHT))
            if new_w < IMAGE_WIDTH:
                img_resized = cv.copyMakeBorder(
                    img_resized, 0, 0, 0, IMAGE_WIDTH - new_w, cv.BORDER_CONSTANT, value=255
                )

            # Przygotowanie tensora wejściowego dla modelu
            input_tensor = transform(image=img_resized)['image'].unsqueeze(0).to(DEVICE)

            # Wykonanie predykcji modelu
            log_probs = model(input_tensor)
            probs_np = torch.exp(log_probs).permute(1, 0, 2).cpu().numpy()[0]
            pred_text = decoder.decode(probs_np).strip()
            gt_text = get_label_from_filename(os.path.basename(f_path))

            # Dopasowanie przewidywanego tekstu do tekstu referencyjnego i zapisanie wyników
            a_gt, a_pred = align_prediction_to_ground_truth(gt_text, pred_text)
            char_true.extend(a_gt)
            char_pred.extend(a_pred)

            # Generowanie wycinków obrazów dla każdego przewidywanego znaku, jeśli spełnia kryteria
            img_stem = os.path.splitext(os.path.basename(f_path))[0]
            _, indices = torch.max(torch.from_numpy(probs_np), dim=-1)
            prev_idx = -1
            for t, idx in enumerate(indices.tolist()):
                if idx != 0 and idx != prev_idx:
                    char = vocabulary.idx_to_char.get(idx, '')
                    if char and char != "[blank]":
                        # Pobranie wycinka obrazu wokół przewidywanego znaku
                        crop = get_crop(img_resized, t)
                        if 0.01 < (np.sum(crop < 200) / (64 * 64)) < 0.60:
                            char_dir = os.path.join(CAPSNET_DATA_DIR, vocabulary.to_safe_folder_name(char))
                            os.makedirs(char_dir, exist_ok=True)
                            cv.imwrite(os.path.join(char_dir, f"{img_stem}_crop_{t}_{idx}.png"), crop)
                prev_idx = idx

    with open(os.path.join(CAPSNET_DATA_DIR, "crnn_error_analysis.json"), "w", encoding="utf-8") as f:
        json.dump({'char_true': char_true, 'char_pred': char_pred}, f, ensure_ascii=False, indent=2)

    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Plik crnn_error_analysis.json i wycinki gotowe w {CAPSNET_DATA_DIR}")


if __name__ == "__main__":
    force_error_analysis()
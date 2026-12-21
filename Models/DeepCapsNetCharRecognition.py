import os
import sys
import random
import warnings
import time
from functools import partial
from collections import Counter, defaultdict
import numpy as np
import cv2 as cv
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as func
from torch.utils.data import DataLoader, Dataset, ConcatDataset, WeightedRandomSampler

from torchvision import datasets
from torchvision.ops import DeformConv2d
import torchvision.transforms as v2
from Models.Evaluation import (
    build_emnist_class_mask,
    calculate_cer,
    calculate_cer_on_hard_cases,
)

# Pasek postępu
try:
    from run_all import epoch_progress_bar
except ImportError:
    def epoch_progress_bar(it, total_epochs, stage_name, initial=0):
        return tqdm(it, total=total_epochs, initial=initial, desc=f"{stage_name} | Epoki", unit="ep", dynamic_ncols=True)

def now():
    """ Zwraca aktualny czas w formacie HH:MM:SS, używany do logowania postępu treningu i debugowania. """
    return time.strftime('%H:%M:%S')

# Globalne konfiguracje
warnings.filterwarnings("ignore")
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
cv.setNumThreads(0)

# Konfiguracja MLflow
mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
try:
    import mlflow
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.search_experiments(max_results=1)
    HAS_MLFLOW = True

except Exception as e:
    # Złapie zarówno brak połączenia z MLflow, jak i brak uprawnień do zapisu w katalogu
    mlflow = None
    tqdm.write(f"Wyłączam MLflow ({mlflow_uri}) z powodu błędu: {e}")
    HAS_MLFLOW = False

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 16
ACCUMULATION_STEPS = 12
WEIGHT_DECAY = 1e-4
SMOOTHING = 0.1
STEPS_PER_EPOCH = 7500
VAL_STEPS_LIMIT = 500

""" MAIN (z dodatkiem PURE)
    Zaczynamy na silnie zaugmentowanych danych łączących EMNIST oraz realne wycinki PURE z CRNN.
    Celem jest budowa szerokiej bazy cech wizualnych i wstępna adaptacja do domeny docelowej od pierwszej epoki.
    Dzięki hybrydzie model uczy się tekstury połączonego pisma, mając jednocześnie geometryczny punkt odniesienia. """
MAIN_EPOCHS = 8
INITIAL_LR = 3.5e-4  # Wyższy niż poprzednie 6e-5, ale mniejszy niż klasyczne 1e-3, bo DeformConv2d i Routing W łatwo destabilizują się przy dużym kroku
MAIN_WORKERS = 4

""" FINE TUNE (wyostrzenie modelu na czystym EMNIST)
    Powrót do czystego zbioru EMNIST (tylko idealne wzorce). Celem jest stabilizacja wag i wyprostowanie filtrów.
    Po kontakcie z szumem w fazie MAIN, model przypomina sobie idealną geometrię znaków, co zapobiega overfittingowi
    do artefaktów preprocessingu. """
FINE_TUNE_EPOCHS = 12 # Używamy większej liczby epok, bo przekazujemy znacznie mnie próbek
FINE_TUNE_LR = 1e-4  # 3.5x mniejszy niż INITIAL_LR, aby wyostrzyć detale rekonstrukcją BCE+SSIM bez nadpisania cech z fazy MAIN
FINE_WORKERS = 2

""" HARD MINING (włączanie decyzyjności modelu)
    Trening na wycinkach PURE oraz zidentyfikowanych błędach CRNN przy zamrożonym backbone.
    Celem jest przełamywanie minimów lokalnych dla krytycznych par znaków (np. g/q, rn/m, S/5). 
    Zamrożenie bazy wizualnej pozwala na wyższy impuls, który re-kalibruje wyłącznie mechanizm 
    routingu i głowice pod specyficzne pomyłki kaskady, chroniąc model przed katastroficznym zapominaniem. """
HARD_MINING_EPOCHS = 8
HARD_MINING_LR = 5.0e-5  # Wyższy impuls niż w FINE_TUNE, potrzebny do przestawienia macierzy routingu W i AttentionRouting na mylone pary CRNN
HARD_WORKERS = 4

# Lokalizacja katalogów danych i wyjściowych
BASE_DIR = os.getenv("BASE_DIR", "/app/Data")
OUTPUT_ROOT = "/app/output_data"

CHECKPOINT_DIR = os.path.join(OUTPUT_ROOT, "checkpoints", "hcr")
MODEL_NAME = "CharLevelCapsNet.pth"

DATA_ROOT_EMNIST = BASE_DIR
DATA_ROOT_PUNCTUATION = os.path.join(BASE_DIR, "punctuation")
CRNN_CUSTOM_SAMPLES = os.environ.get(
    "CRNN_CROPS_DIR",
    "/home/marek/HCR/output_data/crnn_crops"
    if os.path.isdir("/home/marek/HCR/output_data/crnn_crops")
    else os.path.join(OUTPUT_ROOT, "crnn_crops"),
)
PHSF_DATA_PATH = os.path.join(BASE_DIR, "dataset.npz")

# Normalizacja EMNIST używana w treningu i inferencji CapsNet
EMNIST_NORM_MEAN = [0.1307]
EMNIST_NORM_STD = [0.3081]
FINAL_NORM = v2.Normalize(mean=EMNIST_NORM_MEAN, std=EMNIST_NORM_STD)

# Inicjalizacja folderu z checkpointami, jeśli nie istnieje
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def get_unified_htr_char_list():
    """ Jedyna oficjalna, wspólna lista znaków dla CRNN, CapsNetu i całego projektu. """
    return [
        '!', '"', "'", '(', ')', ',', '-', '.', '/',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        ':', ';', '?',
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
        'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
        'U', 'V', 'W', 'X', 'Y', 'Z',
        'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j',
        'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't',
        'u', 'v', 'w', 'x', 'y', 'z',
        'Ó', 'ó', 'Ą', 'ą', 'Ć', 'ć', 'Ę', 'ę', 'Ł', 'ł',
        'Ń', 'ń', 'Ś', 'ś', 'Ź', 'ź', 'Ż', 'ż'
    ]


def get_zone_mapping(encoder):
    """ Tworzy mapowanie stref geometrycznych znaków na podstawie dekodera klas.
        0 - dla wielkich liter i znaków specjalnych (strefa górna/pełna),
        2 - dla liter opadających pod linię bazową (np. g, j, p, q, y, przecinek),
        1 - dla pozostałych, domyślnie małych liter (strefa środkowa). """
    num_classes = encoder.get_num_classes()
    mapping = {i: 1 for i in range(num_classes)}
    upper_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789bdfhkltł!\"'?:()/@#$%^&*ĄĆĘŁŃÓŚŹŻ")
    lower_chars = set("gjpqy,.;ąę")

    for i in range(num_classes):
        char = encoder.decode(i)
        if char in upper_chars:
            mapping[i] = 0
        elif char in lower_chars:
            mapping[i] = 2
    return mapping


class CharLabelEncoder:
    """ Klasa odpowiedzialna za konwersję między znakami tekstowymi a ich indeksami.
        Zsynchronizowana 1:1 z architekturą CRNN (brak spacji, ta sama kolejność),
        aby uniknąć katastrofalnego przetasowania indeksów klas podczas fuzji. """
    def __init__(self):
        """ Tworzy zgodny z CRNN słownik znaków oraz mapowania indeksów w obu kierunkach. """
        self.char_list = ['[blank]'] + get_unified_htr_char_list()
        self.idx_to_char = {i: c for i, c in enumerate(self.char_list)}
        self.char_to_idx = {c: i for i, c in enumerate(self.char_list)}

    def encode(self, char):
        """ Zwraca indeks dla pojedynczego znaku (używane przy PHCF). """
        return self.char_to_idx.get(char)

    def encode_sequence(self, text):
        """ Konwertuje napis na listę indeksów (używane przy IAM Words). """
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode(self, idx_seq, ignore_blanks=True):
        """ Dekoduje indeksy na tekst. Obsługuje zarówno pojedyncze liczby, jak i sekwencje. """
        if isinstance(idx_seq, (int, np.integer)) and not isinstance(idx_seq, bool):
            return self.idx_to_char.get(int(idx_seq), '?')

        if isinstance(idx_seq, torch.Tensor):
            if idx_seq.dim() == 0:
                return self.idx_to_char.get(idx_seq.item(), '?')
            idx_seq = idx_seq.tolist()
        res = []
        for i, idx in enumerate(idx_seq):
            char = self.idx_to_char.get(idx, '')
            if char == '[blank]' and ignore_blanks:
                continue
            if i > 0 and idx == idx_seq[i - 1]:
                continue
            res.append(char)

        return "".join(res)

    def get_num_classes(self):
        """ Zwraca liczbę klas, łącznie z tokenem [blank]. """
        return len(self.char_list)


def _fixed_vector(value, size):
    """ Dopasowuje długość metadanych CRNN, uzupełniając brakujące wartości zerami. """
    if value is None:
        return torch.zeros(size, dtype=torch.float32)
    value = torch.as_tensor(value, dtype=torch.float32).flatten()[:size]
    return func.pad(value, (0, size - value.numel())) if value.numel() < size else value


def _clean_and_center_crop(
    img_uint8: np.ndarray,
    char_hint: str = None,
    reject_invalid: bool = False,
    preserve_line_geometry: bool = False,
) -> np.ndarray | None:
    """Czyści wycinek (polaryzacja, główna składowa + diakrytyki, przycięcie) i centruje na płótnie 64x64.
    Gdy preserve_line_geometry=True (wycinki słów CRNN), zachowuje skalę i położenie pionowe względem wiersza."""
    empty_ret = None if reject_invalid else np.zeros((64, 64), dtype=np.uint8)
    if img_uint8 is None or img_uint8.size == 0:
        return empty_ret

    # Konwersja obrazu 3-kanałowego do skali szarości i wymuszenie typu uint8 [0, 255]
    if img_uint8.ndim == 3:
        img_uint8 = img_uint8[:, :, 0] if img_uint8.shape[2] == 1 else cv.cvtColor(img_uint8, cv.COLOR_BGR2GRAY)
    if img_uint8.dtype != np.uint8:
        img_uint8 = np.clip(img_uint8, 0, 255).astype(np.uint8)
    orig_h, orig_w = img_uint8.shape[:2]
    if orig_h == 0 or orig_w == 0:
        return empty_ret

    # Ujednolicenie polaryzacji po medianie ramki (jasny atrament na czarnym tle) i odrzucenie płaskiego obrazu
    bw_pad = max(1, min(2, orig_h // 8, orig_w // 8))
    border = np.concatenate([img_uint8[:bw_pad].ravel(), img_uint8[-bw_pad:].ravel(),
                             img_uint8[:, :bw_pad].ravel(), img_uint8[:, -bw_pad:].ravel()])
    if float(np.median(border)) > 127.0:
        img_uint8 = 255 - img_uint8
    if int(img_uint8.max()) - int(img_uint8.min()) < 15:
        return empty_ret

    # Binaryzacja Otsu i wybór centralnej składowej głównej (kara dla oddalonych fragmentów przy krawędziach)
    _, thresh = cv.threshold(img_uint8, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    num_labels, labels_cc, stats, _ = cv.connectedComponentsWithStats(thresh, connectivity=8)
    if num_labels <= 1:
        return empty_ret
    cx_img, sigma_x = orig_w * 0.5, max(orig_w * 0.18, 4.5)
    best_score, idx_main = -1.0, 1
    for c in range(1, num_labels):
        x, _, w, _, area = stats[c]
        dist_x = abs((x + w * 0.5) - cx_img)
        touches = (x <= 1) or (x + w >= orig_w - 1)
        pen = 1.0 - 0.7 * float(np.clip((dist_x - orig_w * 0.12) / max(orig_w * 0.25, 1.0), 0.0, 1.0)) if touches else 1.0
        score = (float(area) ** 0.65) * float(np.exp(-0.5 * (dist_x / sigma_x) ** 2)) * pen
        if score > best_score:
            best_score, idx_main = score, c

    # Zachowanie głównego znaku i diakrytyków w pionowym korytarzu; odrzucenie szumu i obcych kresek z boków
    mx, _, mw, _, marea = stats[idx_main]
    mcx, corridor = mx + mw * 0.5, max(mw * 1.15, orig_w * 0.34, 10.0)
    clean_mask = np.where(labels_cc == idx_main, np.uint8(255), np.uint8(0))
    for c in range(1, num_labels):
        x, _, w, _, area = stats[c]
        # Pomijamy główną składową (już dodana) oraz drobny szum (< 1.2% pola głównego znaku)
        if c == idx_main or area < max(2, int(0.012 * marea)):
            continue
        in_corr = abs((x + w * 0.5) - mcx) <= corridor
        touches = (x <= 1) or (x + w >= orig_w - 1)
        if not in_corr and (touches or x + w < mx - 2 or x > mx + mw + 2):
            continue
        clean_mask[labels_cc == c] = 255

    coords = cv.findNonZero(clean_mask)
    if coords is None:
        return empty_ret
    bx, by, bw, bh = cv.boundingRect(coords)

    # Przycięcie zbyt szerokich wycinków w minimum projekcji pionowej (ochrona przed sklejonymi literami)
    wide = char_hint in {'M', 'W', 'm', 'w'} or (char_hint is None and preserve_line_geometry)
    max_asp, crop_asp = (1.75, 1.55) if wide else (1.38, 1.20)
    if bw / float(max(bh, 1)) > max_asp:
        tw = max(4, min(bw, int(round(bh * crop_asp))))

        # Symetryczne przycięcie względem środka bboxa, gdy projekcja jest zbyt wąska
        new_bx = max(0, min(max(0, orig_w - tw), bx + bw // 2 - tw // 2))
        new_bw = min(orig_w - new_bx, tw)
        sl, sr = max(2, int(round(bw * 0.25))), min(bw - 2, int(round(bw * 0.75)))
        if bw >= 6 and sr > sl:
            # Szukamy najcieńszego miejsca (minimum VPP) w środkowej połowie i zostawiamy część bliższą centrum
            vpp = np.where(clean_mask[by:by + bh, bx:bx + bw] > 0, img_uint8[by:by + bh, bx:bx + bw], 0).sum(axis=0)
            cut = sl + int(np.argmin(np.convolve(vpp, (0.25, 0.5, 0.25), mode="same")[sl:sr]))
            if abs(bx + cut * 0.5 - cx_img) <= abs(bx + (cut + bw) * 0.5 - cx_img):
                new_bx, new_bw = max(bx, bx + cut - tw), min(tw, cut)
            else:
                new_bx, new_bw = bx + cut, min(bw - cut, tw)
        bx, bw = new_bx, new_bw
        if bw <= 1 or bh <= 1:
            return empty_ret
        # Dopasowanie bboxa do pozostałego atramentu po przycięciu
        if (sub := cv.findNonZero(clean_mask[by:by + bh, bx:bx + bw])) is not None:
            sbx, sby, bw, bh = cv.boundingRect(sub)
            bx, by = bx + sbx, by + sby

    # Odrzucenie pustych, za niskich lub zbyt wąskich wycinków (łagodniejsze progi dla interpunkcji i wąskich znaków)
    small_punct = {'.', ',', "'", '"', '-', ':', ';'}
    narrow_chars = {'i', 'l', 'I', '1', '(', ')', '/', '!'}
    is_punct = char_hint in small_punct
    if reject_invalid:
        ink_px = int(np.count_nonzero(clean_mask[by:by + bh, bx:bx + bw]))
        min_bw = 4 if char_hint in narrow_chars else 7
        if ink_px < (8 if is_punct else 28):
            return None
        if not is_punct and (bh < max(11, int(orig_h * 0.28)) or bw < min_bw
                             or (char_hint is not None and char_hint not in narrow_chars and bw / float(max(bh, 1)) < 0.20)):
            return None

    # Wycięcie zamaskowanego znaku i normalizacja jasności atramentu (90. percentyl przed skalowaniem)
    char_roi = np.where(clean_mask[by:by + bh, bx:bx + bw] > 0, img_uint8[by:by + bh, bx:bx + bw], 0).astype(np.uint8)
    if char_roi.size == 0:
        return empty_ret
    if (active := char_roi[char_roi > 15]).size > 0 and 5.0 < (p90 := float(np.percentile(active, 90))) < 235.0:
        char_roi = np.clip(char_roi.astype(np.float32) * min(4.0, 240.0 / p90), 0, 255).astype(np.uint8)

    # Dobór skali i pionowego środka (target_cy) względem linii bazowej na płótnie 64x64
    rel_y, rel_h, rel_wh = (by + bh * 0.5) / orig_h, bh / orig_h, bw / orig_h
    if preserve_line_geometry and orig_h >= 24:
        # Wycinki słów CRNN: zachowujemy proporcję wielkości i wysokość znaku w wierszu
        scale = float(np.clip(min(56.0 / orig_h, 58.0 / max(bw, 1), 58.0 / max(bh, 1)), 0.35, 2.6))
        target_cy = int(round(rel_y * 64.0))
    elif is_punct:
        # Interpunkcja: stały rozmiar i pozycja góra/środek/linia bazowa
        size, target_cy = {'.': (10.0, 48), ',': (14.0, 51), '-': (18.0, 32), "'": (12.0, 15), '"': (12.0, 15)}.get(char_hint, (36.0, 38))
        scale = size / float(max(bw, 1) if char_hint == '-' else max(bh, bw, 1))
    elif char_hint is None and ((rel_h < 0.34 and rel_wh < 0.42) or (rel_h < 0.20 and rel_wh < 0.65)):
        # Mały znak bez etykiety (prawdopodobna interpunkcja) — pozycjonowanie z obrazu źródłowego
        scale = float(np.clip(48.0 / orig_h, 0.8, 2.2))
        target_cy = int(np.clip(round(rel_y * 64.0), 10, 54))
    else:
        # Standardowe litery/cyfry z rozróżnieniem wysokości x (małe) i wydłużeń dolnych (g, j, p, q, y, ą, ę)
        if char_hint in {'a', 'c', 'e', 'm', 'n', 'o', 'r', 's', 'u', 'v', 'w', 'x', 'z', 'ć', 'ń', 'ó', 'ś', 'ź', 'ż'}:
            t_size, target_cy = 42.0, 34
        elif char_hint in {'g', 'j', 'p', 'q', 'y', 'ą', 'ę'}:
            t_size, target_cy = 46.0, 35
        else:
            t_size, target_cy = 48.0, 32
        max_sc = 2.4 if (char_hint in narrow_chars or (bw / max(bh, 1) < 0.35 and rel_h >= 0.4)) else 2.8
        scale = min(t_size / float(max(bh, bw, 1)), max_sc)

    # Skalowanie (INTER_AREA przy zmniejszaniu, INTER_CUBIC przy powiększaniu) i ochrona cienkich kresek
    nw, nh = min(64, max(1, int(round(bw * scale)))), min(64, max(1, int(round(bh * scale))))
    resized = cv.resize(char_roi, (nw, nh), interpolation=(cv.INTER_AREA if scale < 1.0 else cv.INTER_CUBIC))
    if scale < 0.65 and np.count_nonzero(char_roi > 32) / max(1, char_roi.size) < 0.22:
        # Delikatne pogrubienie przy silnym zmniejszeniu, żeby cienkie pociągnięcia nie zanikły
        resized = np.clip(0.5 * resized + 0.5 * cv.dilate(resized, np.ones((2, 2), np.uint8)), 0, 255).astype(np.uint8)

    # Wycentrowanie środkiem masy atramentu w poziomie (x=32) i na target_cy w pionie
    M = cv.moments(resized.astype(np.float32))
    cx, cy = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])) if M["m00"] > 0 else (nw // 2, nh // 2)
    if preserve_line_geometry and orig_h >= 24:
        # Zabezpieczenie, aby wycinek nie wyszedł poza pionowe granice płótna
        target_cy = int(np.clip(target_cy, cy + 1, max(cy + 1, 63 - (nh - cy))))

    # Bezpieczne wklejenie na płótno z przycięciem ewentualnych fragmentów poza zakresem [0, 64)
    y0, x0 = target_cy - cy, 32 - cx
    dy0, dy1, dx0, dx1 = max(0, y0), min(64, y0 + nh), max(0, x0), min(64, x0 + nw)
    if dy1 <= dy0 or dx1 <= dx0:
        return empty_ret
    sy0, sx0 = max(0, -y0), max(0, -x0)
    canvas = np.zeros((64, 64), dtype=np.uint8)
    canvas[dy0:dy1, dx0:dx1] = resized[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]

    # Końcowe odrzucenie wycinków, które po normalizacji są zbyt puste lub zbyt ciemne
    if reject_invalid and (int(np.count_nonzero(canvas > 25)) < (10 if is_punct else 35) or int(canvas.max()) < 80):
        return None
    return canvas


def _normalize_char_canvas(
    img_uint8: np.ndarray,
    char_hint: str = None,
    preserve_line_geometry: bool = False,
) -> np.ndarray:
    """ Jedyny wspólny potok normalizacji geometrycznej i rozpiętości kontrastu [5.0, 99.5]
        dla wszystkich zbiorów treningowych (EMNIST, PURE, PHSF, Punctuation, HARD) oraz inferencji. """
    canvas_uint8 = _clean_and_center_crop(img_uint8, char_hint=char_hint, preserve_line_geometry=preserve_line_geometry)
    p_low = float(np.percentile(canvas_uint8, 5.0))
    p_high = float(np.percentile(canvas_uint8, 99.5))
    if p_high - p_low > 10.0:
        canvas_uint8 = np.clip(
            (canvas_uint8.astype(np.float32) - p_low) * (255.0 / (p_high - p_low)),
            0.0,
            255.0,
        ).astype(np.uint8)
    return canvas_uint8


class EMNISTWithContext(Dataset):
    """ EMNIST w jednolitym formacie 8-elementowej próbki, z opcjonalnym cache RAM.
        Kontrakt orientacji: raw_dataset dostarcza surowe, nieprzekształcone EMNIST
        (transform=None). Transpozycję surowego obrazu wykonujemy dokładnie raz,
        przed normalizacją geometryczną. runtime_transform dostaje już poprawnie
        zorientowane płótno 64x64, zarówno przy cache=True, jak i cache=False.
        W cache przechowujemy wyłącznie gotowe płótna uint8, etykiety oraz strefy. """
    def __init__(self, raw_dataset, encoder, zone_map=None, runtime_transform=None, *, cache=False):
        """ Konfiguruje surowe EMNIST, opcjonalny cache oraz wspólne metadane obu trybów. """
        self.cache = bool(cache)
        self.encoder = encoder
        self.zone_map = zone_map or {}
        self.runtime_transform = runtime_transform
        self.emnist_mapping = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        # Obsługa zagnieżdżonych Subset; indeksy zawsze wskazują rzeczywisty surowy zbiór.
        base_ds = raw_dataset
        indices = np.arange(len(raw_dataset), dtype=np.int64)
        while isinstance(base_ds, torch.utils.data.Subset):
            indices = np.asarray(base_ds.indices, dtype=np.int64)[indices]
            base_ds = base_ds.dataset
        if getattr(base_ds, "transform", None) is not None or getattr(base_ds, "target_transform", None) is not None:
            raise ValueError("EMNISTWithContext wymaga surowego zbioru (transform=None, target_transform=None); "
                             "augmentacje przekaż jawnie przez runtime_transform.")

        # Domyślne wartości kontekstu, granic, jakości i prawdopodobieństw bez danych CRNN.
        self._default_context = torch.zeros(1024, dtype=torch.float32)
        self._default_boundaries = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        self._default_quality = torch.tensor(1.0, dtype=torch.float32)
        self._empty_probs = torch.zeros(encoder.get_num_classes(), dtype=torch.float32)
        self._lang_en = torch.tensor(1, dtype=torch.long)

        self.raw_dataset = None if self.cache else raw_dataset
        self._base_ds = None if self.cache else base_ds
        self._indices = None if self.cache else indices
        if self.cache:
            self.images = np.empty((len(indices), *IMAGE_SIZE), dtype=np.uint8)
            labels = np.empty(len(indices), dtype=np.int64)
            for out_idx, src_idx in enumerate(tqdm(indices, desc="Cachowanie EMNIST w RAM", leave=False)):
                canvas, label = self._canonical_item(base_ds, int(src_idx))
                self.images[out_idx], labels[out_idx] = canvas, label
            self.labels = torch.from_numpy(labels)
            self.zones = torch.tensor([self.zone_map.get(int(lbl), 1) for lbl in labels], dtype=torch.long)
            tqdm.write(f"[{now()}] EMNIST: Zbuforowano {len(indices)} próbek ({self.images.nbytes / 1024**2:.1f} MB RAM).")

    def _char(self, raw_label):
        """ Mapuje surową etykietę EMNIST na znak zgodny ze słownikiem. """
        return self.emnist_mapping[raw_label] if 0 <= raw_label < len(self.emnist_mapping) else "?"

    def _canonical_item(self, dataset, index):
        """ Odczytuje surowe dane bez augmentacji, także gdy Dataset nie ma pól data/targets. """
        if getattr(dataset, "data", None) is not None and getattr(dataset, "targets", None) is not None:
            image, raw_label = dataset.data[index], dataset.targets[index]
        else:
            image, raw_label = dataset[index]
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("L"), dtype=np.uint8)
        elif torch.is_tensor(image):
            image = image.detach().cpu().numpy()
        image = np.asarray(image)
        # Usuń pojedynczy kanał, nie zmieniaj wymiarów przestrzennych.
        if image.ndim == 3 and image.shape[0] == 1:
            image = image[0]
        elif image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        if image.ndim != 2 or image.size == 0:
            raise ValueError("Surowa próbka EMNIST musi być niepustym obrazem w skali szarości.")
        if np.issubdtype(image.dtype, np.floating) and float(image.max()) <= 1.0:
            image = image * 255.0
        actual_char = self._char(int(raw_label))

        # Jedyna korekta orientacji: surowy obraz EMNIST -> pionowy znak.
        raw_u8 = np.clip(image, 0, 255).astype(np.uint8)
        canvas = _normalize_char_canvas(raw_u8.T, char_hint=actual_char)
        return canvas, int(self.encoder.char_to_idx.get(actual_char, 0))

    def class_labels(self):
        """ Zwraca etykiety bez augmentacji i respektuje podzbiory oraz brak atrybutu targets. """
        if self.cache:
            return self.labels.detach().cpu().numpy().astype(np.int64)
        targets = getattr(self._base_ds, "targets", None)
        if targets is not None:
            raw = np.asarray(targets, dtype=np.int64)[self._indices]
        else:
            raw = [int(self._base_ds[int(i)][1]) for i in self._indices]
        return np.array([self.encoder.char_to_idx.get(self._char(int(i)), 0) for i in raw], dtype=np.int64)

    def __len__(self) -> int:
        """ Zwraca liczbę dostępnych próbek w zbiorze. """
        return len(self.images) if self.cache else len(self._indices)

    def __getitem__(self, idx):
        """ Zwraca pojedynczą próbkę w ujednoliconym formacie obrazu, etykiety i metadanych. """
        if self.cache:
            canvas, label, zone = self.images[idx], self.labels[idx], self.zones[idx]
        else:
            canvas, label_idx = self._canonical_item(self._base_ds, int(self._indices[idx]))
            label = torch.tensor(label_idx, dtype=torch.long)
            zone = torch.tensor(self.zone_map.get(label_idx, 1), dtype=torch.long)

        # Nie transponujemy ponownie gotowego płótna. Cache i lazy mają identyczne wejście do augmentacji.
        if self.runtime_transform is not None:
            image = self.runtime_transform(Image.fromarray(canvas, mode="L"))
        else:
            image = FINAL_NORM(torch.from_numpy(canvas.astype(np.float32) / 255.0).unsqueeze(0))
        return (image, label, zone, self._default_boundaries, self._default_context,
                self._default_quality, self._empty_probs, self._lang_en)


def RAMCachedEMNIST(raw_dataset, encoder, zone_map=None, runtime_transform=None):
    """ Tworzy wariant EMNIST z cache RAM. """
    return EMNISTWithContext(raw_dataset, encoder, zone_map, runtime_transform, cache=True)


class PHSFDataset(Dataset):
    """ Dataset PHSF z filtrowaniem i mapowaniem etykiet na indeksy klas w encoderze.
        Zawiera Polskie znaki diakrytyczne, cyfry, wielkie i małe litery oraz podstawową interpunkcję. """
    def __init__(self, npz_path, encoder, transform=None, zone_map=None):
        """ Wczytuje archiwum PHSF, mapuje etykiety, filtruje nieczytelne znaki i przygotowuje metadane. """
        self.encoder = encoder
        self.transform = transform
        self.zone_map = zone_map or {}
        self.samples = []

        # Stałe tensory pomocnicze tworzone raz w __init__, aby nie alokować ich przy każdej próbce
        num_classes = self.encoder.get_num_classes()
        self._empty_bnd = torch.zeros(7, dtype=torch.float32)               # Pusty wektor granic stref z CRNN
        self._empty_ctx = torch.zeros(1024, dtype=torch.float32)            # Pusty wektor kontekstu słowa z CRNN
        self._empty_probs = torch.zeros(num_classes, dtype=torch.float32)   # Pusty rozkład prawdopodobieństw z CRNN
        self._zone_tensors = {
            0: torch.tensor(0, dtype=torch.long),
            1: torch.tensor(1, dtype=torch.long),
            2: torch.tensor(2, dtype=torch.long),
        }
        self._default_zone = self._zone_tensors[1]                          # Domyślna strefa geometryczna (fallback)
        self._default_quality = torch.tensor(1.0, dtype=torch.float32)      # Waga jakości źródła (1.0 dla PHSF)
        self._lang_pl = torch.tensor(0, dtype=torch.long)                   # Identyfikator języka (0 = polski)

        # Tabela mapowania (przeniesiona do self, aby była dostępna w metodach)
        self.phsf_mapping = {
            **{str(i): str(i) for i in range(10)},
            '10': 'A', '11': 'a', '12': 'B', '13': 'b', '14': 'C', '15': 'c', '16': 'D', '17': 'd', '18': 'E', '19': 'e',
            '20': 'F', '21': 'f', '22': 'G', '23': 'g', '24': 'H', '25': 'h', '26': 'I', '27': 'i', '28': 'J', '29': 'j',
            '30': 'K', '31': 'k', '32': 'L', '33': 'l', '34': 'M', '35': 'm', '36': 'N', '37': 'n', '38': 'O', '39': 'o',
            '40': 'P', '41': 'p', '42': 'Q', '43': 'q', '44': 'R', '45': 'r', '46': 'S', '47': 's', '48': 'T', '49': 't',
            '50': 'U', '51': 'u', '52': 'V', '53': 'v', '54': 'W', '55': 'w', '56': 'X', '57': 'x', '58': 'Y', '59': 'y',
            '60': 'Z', '61': 'z', '62': 'Ą', '63': 'ą', '64': 'Ć', '65': 'ć', '66': 'Ę', '67': 'ę', '68': 'Ł', '69': 'ł',
            '70': 'Ń', '71': 'ń', '72': 'Ó', '73': 'ó', '74': 'Ś', '75': 'ś', '76': 'Ź', '77': 'ź', '78': 'Ż', '79': 'ż',
            '80': '!', '81': ',', '82': '.', '83': ':', '84': ';', '85': '?', '86': '-', '87': '(', '88': ')'
        }

        if not os.path.exists(npz_path):
            tqdm.write(f'Brak pliku PHSF: {npz_path}.')
            return
        tqdm.write(f'[{now()}] Ładowanie danych PHSF z {npz_path}.')
        raw_images, raw_labels = None, None
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                files = set(data.files)
                raw_images = next((data[k] for k in ('signs', 'images', 'arr_0') if k in files), None)
                raw_labels = next((data[k] for k in ('labels', 'arr_1') if k in files), None)
        except Exception as e:
            tqdm.write(f'Problem z odczytem archiwum PHSF: {e}')
            return

        if raw_images is None or raw_labels is None:
            tqdm.write(f'Niekompletne archiwum PHSF (brak obrazów lub etykiet): {npz_path}.')
            return
        if raw_labels.ndim == 2 and raw_labels.shape[1] == 1:
            raw_labels = raw_labels[:, 0]
        if raw_images.ndim == 0 or raw_labels.ndim != 1 or len(raw_images) != len(raw_labels):
            tqdm.write(f'Niezgodny kształt danych PHSF ({raw_images.shape} vs {raw_labels.shape}): {npz_path}.')
            return

        skipped = {}
        mapped_positions = []
        mapped_label_indices = []

        # Dopasowujemy etykiety PHSF do rzeczywistych znaków i indeksów klas w encoderze
        for idx_raw, raw_label in enumerate(raw_labels):
            label_str = (
                raw_label.decode('utf-8', errors='replace').strip()
                if isinstance(raw_label, (bytes, np.bytes_))
                else str(raw_label).strip()
            )
            actual_char = self.phsf_mapping.get(label_str, label_str)
            label_idx = self.encoder.char_to_idx.get(actual_char)
            if label_idx is None:
                skipped[actual_char] = skipped.get(actual_char, 0) + 1
                continue
            mapped_positions.append(idx_raw)
            mapped_label_indices.append(label_idx)

        if not mapped_positions:
            tqdm.write(f'[{now()}] PHSF: Brak próbek pasujących do encodera.')
            return

        # Wycinamy wyłącznie obrazy z poprawnymi etykietami przed uruchomieniem filtra jakości
        mapped_images = (
            raw_images
            if len(mapped_positions) == len(raw_images)
            else raw_images[np.asarray(mapped_positions, dtype=np.int64)]
        )
        mapped_labels = np.asarray(mapped_label_indices, dtype=np.int64)

        # Budujemy maskę logiczną próbek do zachowania przez istniejący filtr jakości
        keep = self.filter_phsf_valid_indices(mapped_images, mapped_labels, self.encoder)

        # Zapisujemy tylko próbki spełniające kryteria czytelności
        self.samples = [(img, int(lbl)) for img, lbl in zip(mapped_images[keep], mapped_labels[keep])]
        rejected_cnt = int(len(keep) - np.count_nonzero(keep))
        tqdm.write(
            f'[{now()}] PHSF: Załadowano {len(self.samples)} próbek '
            f'(odrzucono {rejected_cnt} pustych/rozlanych).'
        )
        if skipped:
            tqdm.write(f'Najczęstsze pominięte: {dict(list(skipped.items())[:5])}')

    @staticmethod
    def filter_phsf_valid_indices(images: np.ndarray, labels: np.ndarray, encoder) -> np.ndarray:
        """ Wektorowo filtruje puste obrazy, rozlane bloki atramentu
            oraz nieprawidłowo szerokie znaki w zbiorze PHSF. """

        n, num_cls = len(images), int(encoder.get_num_classes())
        keep = np.zeros(n, dtype=bool)

        if n == 0 or num_cls <= 0:
            return keep

        if images.ndim == 4:
            images = images[..., 0] if images.shape[-1] == 1 else images[:, 0]

        _, h, w = images.shape

        # Dopasowanie etykiet do indeksów klas enkodera
        if np.issubdtype(labels.dtype, np.integer):
            lbl_idx = np.where(
                (labels >= 0) & (labels < num_cls), labels, -1
            ).astype(np.int64)
        else:
            lbl_idx = np.array(
                [encoder.char_to_idx.get(str(x), -1) for x in labels],
                dtype=np.int64
            )
            lbl_idx[(lbl_idx < 0) | (lbl_idx >= num_cls)] = -1

        # Osobne kryteria dla wąskich znaków i interpunkcji
        is_narrow = np.array([
            encoder.decode(i) in {'i', 'l', 'I', '1', '(', ')', '/', '!'}
            for i in range(num_cls)
        ] + [False])

        is_punct = np.array([
            encoder.decode(i) in {'.', ',', "'", '"', '-', ':', ';'}
            for i in range(num_cls)
        ] + [False])

        scale = 1.0 if (
            np.issubdtype(images.dtype, np.floating)
            and float(np.nanmax(images[:min(1024, n)])) <= 1.5
        ) else 255.0

        # Przetwarzanie blokowe ograniczające zużycie pamięci RAM
        for s in range(0, n, 8192):
            e = min(n, s + 8192)
            blk = images[s:e].astype(np.float32, copy=True)

            # Ujednolicenie polaryzacji: jasny atrament na ciemnym tle
            border = np.concatenate([
                blk[:, 0, :], blk[:, -1, :],
                blk[:, :, 0], blk[:, :, -1]
            ], axis=1)

            if (inv := np.median(border, axis=1) > 0.5 * scale).any():
                blk[inv] = scale - blk[inv]

            # Wyznaczenie maski atramentu i wymiarów znaku
            ink = blk > 0.16 * scale
            ink_sum = ink.sum(axis=(1, 2))
            rh, ch = ink.any(axis=2), ink.any(axis=1)
            has = rh.any(axis=1)

            bh = np.where(
                has, h - np.argmax(rh[:, ::-1], axis=1) - np.argmax(rh, axis=1), 0
            )
            bw = np.where(
                has, w - np.argmax(ch[:, ::-1], axis=1) - np.argmax(ch, axis=1), 0
            )

            pm, nm = is_punct[lbl_idx[s:e]], is_narrow[lbl_idx[s:e]]

            # Filtracja kontrastu, ilości atramentu, wysokości i proporcji znaków
            keep[s:e] = (
                ((blk.max(axis=(1, 2)) - blk.min(axis=(1, 2))) >= 0.08 * scale)
                & (ink_sum >= np.where(pm, 8, 22))
                & (bh >= np.where(pm, 2, max(8, int(h * 0.28))))
                & ~((~pm) & (bw >= 6) & (bh >= 8)
                    & (ink_sum > 0.74 * np.maximum(1, bw * bh)))
                & ~(nm & (bh >= 10) & (bw > 0.68 * np.maximum(1, bh)))
            )

        return keep

    def __len__(self) -> int:
        """ Zwraca liczbę dostępnych próbek w zbiorze. """
        return len(self.samples)

    def __getitem__(self, idx):
        """ Zwraca pojedynczą próbkę w ujednoliconym formacie obrazu, etykiety i metadanych. """
        img, label = self.samples[idx]
        if isinstance(img, Image.Image):
            raw_arr = np.asarray(img if img.mode == "F" else img.convert("L"))
        else:
            raw_arr = np.asarray(img)
        is_float = np.issubdtype(raw_arr.dtype, np.floating)
        arr = raw_arr.astype(np.float32, copy=False)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] == 1 else arr[..., 0]

        if arr.ndim != 2 or arr.size == 0:
            canvas = np.zeros((64, 64), dtype=np.uint8)
        else:
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            arr_max = float(arr.max())
            if is_float and 0.0 < arr_max <= 1.0 + 1e-5:
                arr *= 255.0
            canvas = _normalize_char_canvas(np.clip(arr, 0, 255).astype(np.uint8), char_hint=self.encoder.decode(label))

        if self.transform:
            img_tensor = self.transform(Image.fromarray(canvas, mode='L'))
        else:
            img_tensor = FINAL_NORM(torch.from_numpy(canvas.astype(np.float32) / 255.0).unsqueeze(0))

        zone_id = int(self.zone_map.get(int(label), 1))
        zone_tensor = self._zone_tensors.get(zone_id, self._default_zone)

        return (
            img_tensor,                                        # 0: Tensor obrazu znaku (1, 64, 64)
            torch.tensor(label, dtype=torch.long),             # 1: Docelowy indeks klasy znaku
            zone_tensor,                                       # 2: Strefa geometryczna z zone_map (0/1/2)
            self._empty_bnd,                                   # 3: Pusty wektor granic stref z CRNN
            self._empty_ctx,                                   # 4: Pusty wektor kontekstu słowa z CRNN
            self._default_quality,                             # 5: Waga jakości źródła (1.0 dla PHSF)
            self._empty_probs,                                 # 6: Pusty rozkład prawdopodobieństw z CRNN
            self._lang_pl,                                     # 7: Identyfikator języka (0 = polski)
        )


class PunctuationFolderDataset(Dataset):
    """ Ładuje dodatkowe próbki interpunkcji z katalogu DATA_ROOT_PUNCTUATION
        (obsługuje nazwy bezpośrednie, sym_<kod_ASCII> oraz aliasy bezpieczne dla Windows)
        i pozycjonuje ciasne wycinki względem linii bazowej. """
    PUNCT_ALIASES = {
        "exclamation": "!", "excl": "!",
        "quote": '"', "dquote": '"', "double_quote": '"',
        "apostrophe": "'", "squote": "'", "single_quote": "'",
        "lparen": "(", "open_paren": "(",
        "rparen": ")", "close_paren": ")",
        "comma": ",",
        "dash": "-", "hyphen": "-", "minus": "-",
        "dot": ".", "period": ".", "fullstop": ".",
        "slash": "/", "fslash": "/", "forward_slash": "/",
        "colon": ":",
        "semicolon": ";",
        "question": "?", "qmark": "?",
    }

    def __init__(self, root_dir, encoder, zone_map=None, transform=None):
        """ Skanuje katalogi interpunkcji, rozpoznaje aliasy znaków i ustala transformację. """
        self.root_dir = root_dir
        self.encoder = encoder
        self.zone_map = zone_map or {}
        self.transform = transform
        self.samples = []

        if not root_dir or not os.path.isdir(root_dir):
            return

        with os.scandir(root_dir) as it_root:
            for entry in it_root:
                if not entry.is_dir():
                    continue
                folder_name = entry.name
                label_idx = self.encoder.char_to_idx.get(folder_name)
                if label_idx is None and folder_name.startswith("sym_"):
                    try:
                        sym_char = chr(int(folder_name.split("_", 1)[1]))
                        label_idx = self.encoder.char_to_idx.get(sym_char)
                    except (ValueError, IndexError):
                        label_idx = None
                if label_idx is None:
                    alias_char = self.PUNCT_ALIASES.get(folder_name.lower())
                    if alias_char is not None:
                        label_idx = self.encoder.char_to_idx.get(alias_char)
                if label_idx is None:
                    continue

                with os.scandir(entry.path) as it_files:
                    for f_entry in it_files:
                        if f_entry.is_file() and f_entry.name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                            self.samples.append((f_entry.path, label_idx))
        self.samples.sort(key=lambda x: x[0])
        if self.samples:
            tqdm.write(f'[{now()}] PunctuationFolderDataset: Załadowano {len(self.samples)} próbek z {root_dir}.')

    def __len__(self) -> int:
        """ Zwraca liczbę dostępnych próbek w zbiorze. """
        return len(self.samples)

    def __getitem__(self, idx):
        # Pobranie ścieżki do pliku obrazu oraz docelowego indeksu klasy ze zbioru interpunkcji
        """ Zwraca pojedynczą próbkę w ujednoliconym formacie obrazu, etykiety i metadanych. """
        img_path, label = self.samples[idx]

        # Wczytanie obrazu z dysku bezpośrednio w skali szarości oraz pobranie liczby klas
        img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
        num_classes = self.encoder.get_num_classes()

        if img is None or img.size == 0:
            # Zabezpieczenie pustym, poprawnie znormalizowanym płótnem z obniżoną wagą jakości
            img_tensor = FINAL_NORM(torch.zeros((1, 64, 64), dtype=torch.float32))
            q_weight = 0.25
        else:
            # Deterministyczna normalizacja geometrii względem linii bazowej
            canvas = _normalize_char_canvas(img, char_hint=self.encoder.decode(int(label)), preserve_line_geometry=False)

            # Konwersja do PIL i augmentacja; bez transformacji stosujemy normalizację EMNIST
            img_pil = Image.fromarray(canvas, mode='L')
            img_tensor = self.transform(img_pil) if self.transform else FINAL_NORM(
                torch.from_numpy(canvas.astype(np.float32) / 255.0).unsqueeze(0))
            q_weight = 1.0

        # Zwrot 8-elementowej krotki zgodnej z kontraktem wejścia CapsNet.
        return (
            img_tensor,                                                         # 0: Tensor obrazu znaku (1, 64, 64)
            torch.tensor(label, dtype=torch.long),                              # 1: Docelowy indeks klasy znaku interpunkcyjnego
            torch.tensor(self.zone_map.get(int(label), 1), dtype=torch.long),   # 2: Strefa geometryczna pobrana z mapy zone_map
            torch.zeros(7, dtype=torch.float32),                                # 3: Pusty wektor granic stref z CRNN (brak sekwencji słowa)
            torch.zeros(1024, dtype=torch.float32),                             # 4: Pusty wektor kontekstu słowa z CRNN
            torch.tensor(q_weight, dtype=torch.float32),                        # 5: Waga jakości źródła (1.0 dla czystych, 0.25 dla uszkodzonych)
            torch.zeros(num_classes, dtype=torch.float32),                      # 6: Pusty rozkład prawdopodobieństw z CRNN
            torch.tensor(2, dtype=torch.long),                                  # 7: Identyfikator języka (2 = interpunkcja neutralna językowo)
        )
    

class HardCharsDataset(Dataset):
    """ Dataset zoptymalizowany pod kątem oszczędności RAM i szybkości inicjalizacji. """
    def __init__(self, root_dir, encoder, case_type="hard", transform=None, zone_map=None, prevalidated_samples=None):
        """ Skanuje wycinki CRNN, odrzuca uszkodzone obrazy i przygotowuje listę próbek. """
        self.root_dir = root_dir
        self.encoder = encoder
        self.case_type = case_type
        self.transform = transform
        self.zone_map = zone_map
        if prevalidated_samples is not None:
            self.samples = list(prevalidated_samples)
            return
        self.samples = []
        # Weryfikacja istnienia katalogu
        if not os.path.isdir(root_dir):
            tqdm.write(f'[{now()}] Ścieżka {root_dir} nie istnieje.')
            return

        # Wczytywanie próbek z katalogu, z uwzględnieniem podkatalogów dla znaków i typów przypadków
        with os.scandir(root_dir) as it_root:
            for entry in it_root:
                if not entry.is_dir():
                    continue
                char_folder = entry.name
                label_idx = self.encoder.char_to_idx.get(char_folder)
                if label_idx is None and char_folder.endswith("_cap"):
                    label_idx = self.encoder.char_to_idx.get(char_folder[:-4])
                if label_idx is None and char_folder.startswith("sym_"):
                    try:
                        sym_char = chr(int(char_folder.split("_", 1)[1]))
                        label_idx = self.encoder.char_to_idx.get(sym_char)
                    except (ValueError, IndexError):
                        label_idx = None

                if label_idx is None:
                    continue
                target_path = os.path.join(entry.path, case_type)
                if not os.path.isdir(target_path):
                    continue

                # Obsługa plików obrazów i odpowiadających im plików .npz
                with os.scandir(target_path) as it_target:
                    for f_entry in it_target:
                        if f_entry.is_file() and f_entry.name.lower().endswith(('.png', '.jpg')):
                            img_path = f_entry.path
                            npy_path = os.path.splitext(img_path)[0] + ".npz"
                            self.samples.append((img_path, npy_path, label_idx))

        # Deterministyczne sortowanie usuwa błędy losowego podziału train/val
        self.samples.sort(key=lambda x: x[0])

        # Odrzucenie pustych, rozmytych lub uszkodzonych wycinków przed podziałem train/val
        valid_samples = []
        rejected_cnt = 0
        for img_path, npy_path, label_idx in self.samples:
            raw_img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
            if raw_img is None or raw_img.size == 0:
                rejected_cnt += 1
                continue
            gt_char = self.encoder.decode(int(label_idx))
            checked = _clean_and_center_crop(
                raw_img,
                char_hint=gt_char,
                reject_invalid=True,
                preserve_line_geometry=True,
            )
            if checked is None:
                rejected_cnt += 1
                continue
            valid_samples.append((img_path, npy_path, label_idx))
        self.samples = valid_samples
        tqdm.write(
            f'[{now()}] Załadowano {len(self.samples)} czytelnych próbek ze zbioru {case_type.upper()} '
            f'(odrzucono {rejected_cnt} pustych/uszkodzonych wycinków).'
        )

    def __len__(self) -> int:
        """ Zwraca liczbę dostępnych próbek w zbiorze. """
        return len(self.samples)

    def __getitem__(self, idx):
        """ Zwraca pojedynczą próbkę w ujednoliconym formacie obrazu, etykiety i metadanych. """
        sample = self.samples[idx]
        num_classes = self.encoder.get_num_classes()
        # Inicjalizacja zmiennych metadanych dla próbki
        raw_boundaries = raw_context = raw_probs = zone_val = None
        lang_id_int = 0

        def _read_meta(src):
            """ Funkcja pomocnicza do odczytu metadanych z pliku .npz lub słownika. """
            raw_lang = src.get("lang_id")
            raw_zone = src.get("zone")
            lang_arr = np.asarray(raw_lang).reshape(-1) if raw_lang is not None else None
            zone_arr = np.asarray(raw_zone).reshape(-1) if raw_zone is not None else None
            return (
                src.get("boundaries"),
                src["context_vec"] if "context_vec" in src else src.get("context"),
                src["crnn_probs"] if "crnn_probs" in src else src.get("probs"),
                int(lang_arr[0]) if lang_arr is not None and lang_arr.size else 0,
                int(zone_arr[0]) if zone_arr is not None and zone_arr.size else None,
            )

        # Dataset sam tworzy trójki (ścieżka obrazu, ścieżka .npz, etykieta).
        # Metadane opcjonalnego pliku .npz nadal mogą używać starych nazw kluczy.
        img_path, npy_path, label_raw = sample
        label_int = int(label_raw)
        if os.path.exists(npy_path):
            try:
                with np.load(npy_path, allow_pickle=False) as meta:
                    raw_boundaries, raw_context, raw_probs, lang_id_int, zone_val = _read_meta(meta)
            except Exception:
                pass

        # Wyznaczenie strefy geometrycznej znaku
        if zone_val is not None:
            zone_int = int(zone_val)
        elif isinstance(self.zone_map, dict):
            zone_int = int(self.zone_map.get(label_int, 1))
        else:
            zone_int = 1

        # Rzutowanie metadanych na tensory o stałych wymiarach, aby uniknąć problemów z różnymi rozmiarami wejść w CRNN
        boundaries_t = _fixed_vector(raw_boundaries, 7)
        context_t = _fixed_vector(raw_context, 1024)
        probs_t = _fixed_vector(raw_probs, num_classes)

        # Wyliczenie realnej wagi jakości próbki na podstawie typu zbioru (pure vs hard_case) oraz rozkładu CRNN
        probs_sum = float(probs_t.sum().item())
        has_valid_probs = (probs_sum > 0.1) and (0 <= label_int < num_classes)
        case_lower = str(self.case_type).lower()

        # Dla znaków PURE dodatkowo przekazujemy wagę jakości w zależności od pewności CRNN
        if case_lower == "pure":
            if has_valid_probs:
                p_true = float(probs_t[label_int].item())
                q_weight = float(np.clip(0.85 + 0.15 * p_true, 0.85, 1.0))
            else:
                q_weight = 0.95
        # Dla znaków HARD waga jakości jest obniżana w zależności od marginesu błędu CRNN
        else:
            if has_valid_probs:
                p_true = float(probs_t[label_int].item())
                p_max = float(probs_t.max().item())
                wrong_margin = max(0.0, p_max - p_true)
                q_weight = float(np.clip(0.85 - 0.40 * wrong_margin, 0.45, 0.85))
            else:
                q_weight = 0.65

        # Wczytanie obrazu z dysku i normalizacja spójna 1:1 z walidacją z __init__ oraz zbiorami PHSF/Punctuation
        img = cv.imread(img_path, cv.IMREAD_GRAYSCALE) if img_path else None
        if img is None or img.size == 0:
            # Zastępczy pusty obraz oznaczamy niższą wagą jakości.
            img_tensor = FINAL_NORM(torch.zeros((1, 64, 64), dtype=torch.float32))
            q_weight = 0.25
        else:
            # Normalizacja z zachowaniem geometrii linii bazowej i skali znaku.
            canvas = _normalize_char_canvas(img, char_hint=self.encoder.decode(label_int), preserve_line_geometry=True)
            img_tensor = self.transform(Image.fromarray(canvas, mode="L")) if self.transform else FINAL_NORM(
                torch.from_numpy(canvas.astype(np.float32) / 255.0).unsqueeze(0))

        return (
            img_tensor,
            torch.tensor(label_int, dtype=torch.long),
            torch.tensor(zone_int, dtype=torch.long),
            boundaries_t,
            context_t,
            torch.tensor(q_weight, dtype=torch.float32),
            probs_t,
            torch.tensor(lang_id_int, dtype=torch.long),
        )


def squash(x, dim=-1):
    """ Nieliniowość 'Squashing' specyficzna dla sieci kapsułkowych.
        Działa jak funkcja normalizująca, która:
        1. Skaluje długość krótkich wektorów do bliskiej 0 (brak pewności).
        2. Skaluje długość długich wektorów do bliskiej 1 (wysoka pewność).
        3. Zachowuje kierunek wektora (to kluczowe, bo kierunek koduje cechy znaku, np. rotację). """
    # Definiujemy x_f, czyli tensor wejściowy w precyzyjniejszym typie obliczeniowym, aby uniknąć problemów z precyzją przy float16/bfloat16
    out_dtype = x.dtype
    work_dtype = torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    x_f = x.to(dtype=work_dtype)

    # Obliczamy normę wektora wzdłuż wymiaru kapsułkowego, dodając małą wartość epsilon, aby uniknąć dzielenia przez zero
    squared_norm = (x_f ** 2).sum(dim=dim, keepdim=True)
    norm = torch.sqrt(squared_norm + 1e-8)
    scale = squared_norm / (1.0 + squared_norm)

    # Zwracamy tensor wyjściowy w oryginalnym typie danych, skalując go zgodnie z nieliniowością squash
    out = scale * (x_f / norm)
    return out.to(dtype=out_dtype)


class PrimaryCaps(nn.Module):
    """ Warstwa Primary Capsules. Konwertuje cechy splotowe na wektory, wzbogacając je o mapy współrzędnych X i Y
        w celu zachowania informacji o położeniu przestrzennym. """
    def __init__(self, in_channels=256, out_channels=32, dim_caps=8, kernel_size=5, stride=2):
        """ Konfiguruje konwolucję kapsuł pierwotnych oraz liczbę i wymiar kapsuł. """
        super(PrimaryCaps, self).__init__()
        self.conv2d = nn.Conv2d(
            in_channels=in_channels + 2,
            out_channels=out_channels * dim_caps,
            kernel_size=kernel_size,
            stride=stride,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels * dim_caps)
        self.dim_caps = dim_caps

    def forward(self, x):
        """ Wyznacza wektory kapsuł pierwotnych i stosuje nieliniowość squash. """
        batch_size, _, h, w = x.size()
        grid_x = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype)
        grid_y = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype)
        mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing='ij')
        coords = torch.stack([mesh_x, mesh_y], dim=0).unsqueeze(0).expand(batch_size, -1, -1, -1)
        x = torch.cat([x, coords], dim=1)
        outputs = self.bn(self.conv2d(x))
        h_out, w_out = outputs.shape[2], outputs.shape[3]
        outputs = outputs.view(batch_size, -1, self.dim_caps, h_out, w_out)
        outputs = outputs.permute(0, 1, 3, 4, 2).contiguous()
        outputs = outputs.view(batch_size, -1, self.dim_caps)

        return squash(outputs)


class AttentionRouting(nn.Module):
    """ Iteracyjny routing kapsułkowy z wyuczalnym mechanizmem uwagi i rywalizacją między klasami. """
    def __init__(self, dim_caps=32):
        """ Inicjalizuje parametry routingu opartego na mechanizmie uwagi. """
        super().__init__()
        self.scale = (dim_caps ** 0.5)
        self.W_q = nn.Linear(dim_caps, dim_caps, bias=False)
        self.W_k = nn.Linear(dim_caps, dim_caps, bias=False)

    def forward(self, u_hat, num_iterations=3):
        """ Agreguje głosy kapsuł według iteracyjnej uwagi i zwraca kapsuły klas. """
        iterations = 3 if (num_iterations is None or num_iterations < 1) else int(num_iterations)
        # Projekcja kluczy dla kapsuł pierwotnych
        K = self.W_k(u_hat)
        # Wstępny rozkład zgodności z kontekstu globalnego kapsuł pierwotnych
        context = u_hat.mean(dim=1, keepdim=True)
        Q_init = self.W_q(context)
        b_ij = (Q_init * K).sum(dim=-1, keepdim=True) / self.scale

        for it in range(iterations):
            # Konkurencyjny softmax po wymiarze klas, aby każda kapsuła pierwotna głosowała między znakami
            c_ij = torch.softmax(b_ij, dim=2)
            s_j = (c_ij * u_hat).sum(dim=1, keepdim=False)
            # Aktualizacja zgodności dla kolejnych iteracji
            if it < iterations - 1:
                v_j = squash(s_j, dim=-1)
                Q = self.W_q(v_j).unsqueeze(1)
                b_ij = b_ij + (Q * K).sum(dim=-1, keepdim=True) / self.scale

        return s_j


class DeformableBlock(nn.Module):
    """ Blok z konwolucją deformowalną. Uczy się przesunięć, aby dopasować siatkę do krzywizny znaku. """
    def __init__(self, in_channels, out_channels, stride=1):
        """ Konfiguruje konwolucję deformowalną oraz predykcję przesunięć siatki próbkowania. """
        super(DeformableBlock, self).__init__()
        # Warstwa przewidująca przesunięcia pikseli
        self.offset_conv = nn.Conv2d(in_channels, 2 * 3 * 3, kernel_size=3, padding=1, stride=stride)
        # Właściwa konwolucja deformowalna
        self.dcn = DeformConv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn = nn.InstanceNorm2d(out_channels, affine=True)
        self.prelu = nn.PReLU(out_channels)

    def forward(self, x):
        """ Wyznacza przesunięcia lokalne i oblicza deformowalne mapy cech. """
        offsets = self.offset_conv(x)
        out = self.dcn(x, offsets)
        out = self.bn(out)
        return self.prelu(out)


class SpatialAttention(nn.Module):
    """ Wzmacnia istotne obszary przestrzenne mapy cech i tłumi tło oraz artefakty
        niedokładnego wycięcia znaku. """
    def __init__(self, kernel_size=7):
        """ Inicjalizuje konwolucję generującą przestrzenną maskę uwagi. """
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size,
            padding=kernel_size // 2, bias=False
        )

    def forward(self, x):
        """ Wyznacza maskę uwagi na podstawie średniej i maksymalnej aktywacji wzdłuż kanałów. """
        avg_pool = x.mean(dim=1, keepdim=True)
        max_pool = x.amax(dim=1, keepdim=True)
        attention = torch.sigmoid(
            self.conv(torch.cat([avg_pool, max_pool], dim=1))
        )
        return x * attention


class CapsNet(nn.Module):
    """ Implementacja Capsule Network dedykowana do rozpoznawania trudnych/niejednoznacznych znaków.
        Wzbogacona o dedykowaną głowicę oceniającą pewność predykcji dla modelu językowego. """
    def  __init__(self, num_classes=93, context_dim=1024):
        """ Inicjalizuje ekstraktor cech, kapsuły, routing, fuzję kontekstu i wszystkie głowice. """
        super().__init__()
        self.num_classes = num_classes
        self.context_dim = context_dim

        """ Ekstraktor cech, po kolei: DeformableBlock (1 → 64), DeformableBlock (64 → 128),
            DeformableBlock (128 → 256) ze spadkiem rozdzielczości 64x64 → 32x32 oraz SpatialAttention.
            Uczy się adaptacyjnych przesunięć siatki dla krzywych/pochylonych znaków, zachowuje
            połączenia rezydualne i tłumi tło oraz artefakty brzegowe wycinków CRNN (PURE/HARD). """
        self.backbone = nn.Sequential(
            DeformableBlock(1, 64, stride=1),
            DeformableBlock(64, 128, stride=1),
            DeformableBlock(128, 256, stride=2),
            SpatialAttention()
        )

        """ PrimaryCaps — tworzy 1600 kapsuł pierwotnych (po 8 wymiarów każda):
            1. Obraz wejściowy 64x64 po przejściu przez backbone (DeformableBlock ze stride=2) ma wymiar 32x32.
            2. Konwolucja z jądrem kernel_size=5 i krokiem stride=3 (bez paddingu) daje siatkę:
               floor((32 - 5) / 3) + 1 = 9 + 1 = 10x10 pozycji przestrzennych.
            3. Przy out_channels=16 otrzymujemy: 10 * 10 * 16 = 1600 kapsuł, co dzieli się
               równo przez num_groups=16 (po 100 kapsuł na grupę). """
        self.primary = PrimaryCaps(in_channels=256, out_channels=16, dim_caps=8, kernel_size=5, stride=3)
        self.num_primary = 1600
        # Dzielimy wejście na 16 niezależnych podprzestrzeni
        self.num_groups = 16
        self.caps_per_group = self.num_primary // self.num_groups
        # Macierz wag (Złota strefa inicjalizacji: 0.1)
        self.W = nn.Parameter(torch.randn(1, self.num_groups, self.caps_per_group, num_classes, 32, 8) * 0.1)

        # Routing z użyciem mechanizmu atencji
        self.routing = AttentionRouting(dim_caps=32)

        # Projekcje sygnałów kontekstowych z CRNN (kontekst słowa, rozkład klas CRNN, strefy geometryczne, język)
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, 128, bias=False),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, num_classes, bias=False),
        )

        # Projekcja rozkładu prawdopodobieństw z CRNN (prawdopodobieństwa klas, geometria, język) do przestrzeni kapsułek
        self.crnn_prob_proj = nn.Linear(num_classes, num_classes, bias=False)
        nn.init.normal_(self.crnn_prob_proj.weight, mean=0.0, std=0.02)
        self.geom_proj = nn.Linear(7, num_classes, bias=False)
        self.lang_embed = nn.Embedding(3, num_classes, padding_idx=2)
        nn.init.zeros_(self.lang_embed.weight)
        self.context_gate_scale = nn.Parameter(torch.tensor(0.15))

        # Głowice pomocnicze
        self.dropout = nn.Dropout(p=0.2)
        self.zone_head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(inplace=False), nn.Dropout(p=0.3), nn.Linear(64, 3))

        # Głowica pewności - ocenia, czy geometria znaku jest spójna (kluczowe dla Transformera)
        self.certainty_head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(inplace=False), nn.Linear(16, 1), nn.Sigmoid())

        """ Dekoder rekonstrukcyjny wykorzystuje trzy warstwy Linear (32 → 128 → 256 → 1024),
            przekształcając wektor kapsułki w obraz 32 × 32 piksele i wymuszając zachowanie
            informacji o kształcie oraz położeniu znaku. Na koniec Sigmoid, żeby przekształcić wynik
            do zakresu [0, 1] i Unflatten, aby uzyskać obraz wyjściowy o wymiarach (1, 32, 32). """
        self.decoder = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(False),
            nn.Linear(128, 256),
            nn.ReLU(False),
            nn.Linear(256, 1024),
            nn.Sigmoid(),
            nn.Unflatten(1, (1, 32, 32))
        )

    def set_dropout_state(self, active: bool):
        """ Włącza lub wyłącza wszystkie warstwy Dropout w sieci bez zmiany trybu model.train()/eval().
            Przydatne do wymuszenia MC Dropout w inferencji lub wyłączenia go w treningu. """
        self.dropout_active = active
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                if not hasattr(m, "_base_p"):
                    m._base_p = m.p
                m.p = m._base_p if active else 0.0

    def forward(self, x, y=None, word_context=None, confidence=None, crnn_probs=None, boundaries=None,
                num_iterations=3, force_dropout=False, lang_id=None) -> dict:
        # Usunąłem moduł STN, ponieważ deformowalny blok DeformableBlock już uczy się przesunięć i dopasowuje siatkę do krzywizny znaku
        features = self.backbone(x)

        # Ekstrakcja PrimaryCaps
        u = self.primary(features)
        batch_size = u.size(0)

        # Grupowana projekcja macierzowa i routing oparty na mechanizmie uwagi
        u_grouped = u.view(batch_size, self.num_groups, self.caps_per_group, 1, -1, 1)
        u_hat = torch.matmul(self.W, u_grouped).squeeze(-1)
        u_hat_reshaped = u_hat.view(batch_size * self.num_groups, self.caps_per_group, self.num_classes, 32)
        v_j_grouped = self.routing(u_hat_reshaped, num_iterations=num_iterations)
        v_j_unflattened = v_j_grouped.view(batch_size, self.num_groups, self.num_classes, 32)

        # Sumujemy głosy 16 grup kapsuł i wzmacniamy sygnał używając sqash, żeby długość wektora kapsułki reprezentowała pewność predykcji
        s_final = v_j_unflattened.sum(dim=1) * (self.num_groups ** -0.5)

        # Modulacja aktywacji kapsułek przez metadane z CRNN (zachowuje kierunek wektora pozy)
        total_bias = torch.zeros((batch_size, self.num_classes), device=x.device, dtype=s_final.dtype)
        keep_crnn_signals = (
            (torch.rand((batch_size, 1), device=x.device) > 0.35).to(s_final.dtype)
            if self.training
            else None
        )

        """ Jako dodatkowy sygnał kontekstowy możemy podać:
            1. Wektor kontekstu słowa (np. z CRNN) o wymiarze 1024, który jest projekcją globalną z CRNN.
            2. Rozkład prawdopodobieństw klas z CRNN (np. 94 klasy dla EMNIST) w formie wektora softmax.
            3. Wektor stref geometrycznych (7 wymiarów) z CRNN, który opisuje położenie znaku w obrazie.
            4. Identyfikator języka (0 = PL, 1 = EN, 2 = neutralny padding_idx), który może być użyty
               do modulacji aktywacji kapsułek w zależności od języka."""
        if word_context is not None:
            ctx_f = word_context.to(device=x.device, dtype=s_final.dtype)
            if ctx_f.dim() == 1:
                ctx_f = ctx_f.unsqueeze(0).expand(batch_size, -1)

            if ctx_f.size(-1) != self.context_dim:
                # Dopasowanie wektora kontekstu do wymiaru self.context_dim przez padding zerami
                padded_ctx = torch.zeros((batch_size, self.context_dim), device=x.device, dtype=s_final.dtype)
                min_ctx = min(ctx_f.size(-1), self.context_dim)
                padded_ctx[:, :min_ctx] = ctx_f[:, :min_ctx]
                ctx_f = padded_ctx
            has_ctx = (ctx_f.abs().sum(dim=-1, keepdim=True) > 1e-6).to(s_final.dtype)

            if keep_crnn_signals is not None:
                # Szum zapobiega zapamiętaniu wektora konkretnego słowa z małego zbioru PURE/HARD
                ctx_f = ctx_f + torch.randn_like(ctx_f) * 0.15
                has_ctx = has_ctx * keep_crnn_signals
            total_bias = total_bias + self.context_proj(ctx_f).to(s_final.dtype) * has_ctx

        if crnn_probs is not None:
            # Dopasowanie rozkładu prawdopodobieństw CRNN do wymiaru self.num_classes przez padding zerami lub przycinanie
            crnn_p = crnn_probs.to(device=x.device, dtype=s_final.dtype)

            # Zabezpieczenie przed niezgodnością wymiarów CRNN z wymiarem self.num_classes
            if crnn_p.dim() == 1:
                crnn_p = crnn_p.unsqueeze(0).expand(batch_size, -1)
            if crnn_p.size(-1) != self.num_classes:
                padded_p = torch.zeros((batch_size, self.num_classes), device=x.device, dtype=s_final.dtype)
                min_cls = min(crnn_p.size(-1), self.num_classes)
                padded_p[:, :min_cls] = crnn_p[:, :min_cls]
                crnn_p = padded_p

            # Zabezpieczenie przed niezgodnością wymiarów confidence z batch_size
            has_probs = (crnn_p.abs().sum(dim=-1, keepdim=True) > 1e-6).to(s_final.dtype)
            if confidence is not None:
                conf_f = torch.as_tensor(confidence, device=x.device, dtype=s_final.dtype).reshape(-1)
                if conf_f.numel() == 1 and batch_size > 1:
                    conf_f = conf_f.expand(batch_size)
                elif conf_f.numel() != batch_size:
                    raise ValueError(
                        f"Niezgodny rozmiar confidence: oczekiwano 1 lub {batch_size}, otrzymano {tuple(conf_f.shape)}."
                    )
                conf_f = conf_f.unsqueeze(1).clamp(0.0, 1.0)
                has_probs = has_probs * conf_f

            # Zabezpieczenie przed nadmiernym dopasowaniem do sygnałów CRNN w treningu poprzez losowe wyciszanie 30% próbek
            if keep_crnn_signals is not None:
                has_probs = has_probs * keep_crnn_signals
                corrupt_mask = (torch.rand((batch_size, 1), device=x.device) < 0.30).to(s_final.dtype)
                rand_dist = torch.softmax(torch.randn_like(crnn_p), dim=-1)
                crnn_p = crnn_p * (1.0 - 0.75 * corrupt_mask) + rand_dist * (0.75 * corrupt_mask)
            total_bias = total_bias + self.crnn_prob_proj(crnn_p).to(s_final.dtype) * has_probs

        if boundaries is not None:
            bnd_f = boundaries.to(device=x.device, dtype=s_final.dtype)
            if bnd_f.dim() == 1:
                bnd_f = bnd_f.unsqueeze(0).expand(batch_size, -1)
            if bnd_f.size(-1) == 7:
                is_nonzero = bnd_f.abs().sum(dim=-1, keepdim=True) > 1e-6
                is_emnist_dummy = (
                    (bnd_f[:, 0:1] == 0.0)
                    & (bnd_f[:, 1:2] == 0.0)
                    & (bnd_f[:, 2:3] == 1.0)
                    & (bnd_f[:, 3:4] == 1.0)
                    & (bnd_f[:, 4:5] == 0.0)
                )
                has_bnd = (is_nonzero & ~is_emnist_dummy).to(s_final.dtype)
                if self.training:
                    has_bnd = has_bnd * (torch.rand((batch_size, 1), device=x.device) > 0.30).to(s_final.dtype)
                total_bias = total_bias + self.geom_proj(bnd_f).to(s_final.dtype) * has_bnd

        if lang_id is not None:
            lang_idx = torch.as_tensor(lang_id, device=x.device, dtype=torch.long).view(-1)
            if lang_idx.numel() == 1 and batch_size > 1:
                lang_idx = lang_idx.expand(batch_size)
            lang_idx = torch.where((lang_idx >= 0) & (lang_idx <= 1), lang_idx, torch.full_like(lang_idx, 2))
            if self.training:
                drop_lang = torch.rand(batch_size, device=x.device) < 0.25
                lang_idx = torch.where(drop_lang, torch.full_like(lang_idx, 2), lang_idx)
            total_bias = total_bias + self.lang_embed(lang_idx).to(s_final.dtype)
        gate_strength = torch.clamp(self.context_gate_scale, min=0.0, max=0.35)
        context_gate = 1.0 + torch.tanh(total_bias).unsqueeze(-1) * gate_strength
        s_final = s_final * context_gate

        # Nieliniowość Squash w precyzji >= float32 (ochrona przed underflow/overflow w float16 AMP)
        work_dtype = torch.float32 if s_final.dtype in (torch.float16, torch.bfloat16) else s_final.dtype
        v_j_f = squash(s_final.to(dtype=work_dtype), dim=-1)
        classes_norms = torch.sqrt((v_j_f ** 2).sum(dim=-1) + 1e-8)
        v_j = v_j_f.to(dtype=s_final.dtype)

        # Zwracamy prawdopodobieństwa klas w postaci softmax, z wykluczeniem tokenu [blank] pod indeksem 0
        probs = torch.softmax(classes_norms, dim=-1)
        if self.num_classes > 1:
            probs = probs.clone()
            probs[:, 0] = 0.0

        # Normalizacja długości kapsuł do rozkładu prawdopodobieństwa (suma = 1.0) w float32 przed entropią Shannona
        p_dist = probs.float()
        p_dist = p_dist / p_dist.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        entropy = -(p_dist * torch.log(p_dist.clamp_min(1e-8))).sum(dim=-1)
        # Wybór kapsułek do dekodowania i oceny pewności (z wykluczeniem tokenu [blank] pod indeksem 0)
        valid_norms = classes_norms.detach().clone()
        if self.num_classes > 1:
            valid_norms[:, 0] = -1.0
        pred_indices = valid_norms.argmax(dim=-1)
        y_indices = pred_indices if y is None else y
        batch_arange = torch.arange(batch_size, device=v_j.device)

        """ W treningu Dropout jest aktywny dopiero od 2. epoki (dropout_active=True),
            natomiast w inferencji może zostać wymuszony przez MC Dropout (force_dropout=True) """
        apply_dropout = (self.training and getattr(self, "dropout_active", True)) or force_dropout

        # Dekoder rekonstrukcyjny oraz głowice stref i geometrii korzystają z etykiety (w treningu) lub argmax (w inferencji)
        masked_v = v_j[batch_arange, y_indices]
        stochastic_v = func.dropout(masked_v, p=self.dropout.p, training=apply_dropout)

        """ Głowica pewności (certainty_head) zawsze ocenia wektor kapsułki zwycięskiej, dzięki czemu
            rozkład wejściowy jest identyczny w treningu i inferencji (brak zawyżania pewności przy pomyłkach). """
        pred_v = v_j[batch_arange, pred_indices]
        certainty_in = func.dropout(pred_v, p=self.dropout.p, training=apply_dropout)
        reconstruction = self.decoder(stochastic_v)
        z_logits = self.zone_head(stochastic_v)
        certainty = self.certainty_head(certainty_in)

        """ Wynik końcowy zawiera zarówno surowe wektory kapsułek, jak i prawdopodobieństwa klas, entropię, rekonstrukcję oraz ocenę pewności,
            nie ma g_stats, bo nie jest używana w tym modelu. """
        return {
            "norms": classes_norms,
            "probs": probs,
            "entropy": entropy,
            "reconstruction": reconstruction,
            "z_logits": z_logits,
            "certainty": certainty,
            "capsules": v_j,
        }

    def freeze_backbone(self):
        """ Zamraża początkowe warstwy backbone przed fazą HARD_MINING. """
        for name, param in self.named_parameters():
            if "backbone.0" in name or "backbone.1" in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
        tqdm.write('Backbone częściowo odmrożony (Deformable + Attention).')

    def unfreeze_backbone(self):
        """ Przywraca możliwość aktualizacji wszystkich parametrów modelu. """
        for param in self.parameters():
            param.requires_grad = True
        tqdm.write(f'[{now()}] Cały model odmrożony.')

    def predict_char(self, crop_tensor, encoder, word_context=None, confidence=None, boundaries=None, crnn_probs=None, mc_samples=8, lang_id=None):
        """ Metoda inferencyjna z TTA (Test-Time Augmentation). 
            Generuje warianty geometryczne wycinka (przesunięcia poziome i lekkie zwężenie), przechodzi przez sieć
            w jednym zbatchowanym przebiegu, a następnie uśrednia surowe wektory kapsułek (v_j) zamiast gotowych prawdopodobieństw. 
            Dzięki temu model uodparnia się na błędy wycięcia (croppingu) z CRNN. """
        self.eval()
        if crop_tensor.dim() == 3:
            crop_tensor = crop_tensor.unsqueeze(0)
        elif crop_tensor.dim() != 4 or crop_tensor.size(0) != 1:
            raise ValueError(
                f"predict_char oczekuje pojedynczego wycinka znaku [C, H, W] lub [1, C, H, W], otrzymano {tuple(crop_tensor.shape)}."
            )
        std_val = float(EMNIST_NORM_STD[0]) if isinstance(EMNIST_NORM_STD, (list, torch.Tensor)) else float(EMNIST_NORM_STD)
        mean_val = float(EMNIST_NORM_MEAN[0]) if isinstance(EMNIST_NORM_MEAN, (list, torch.Tensor)) else float(EMNIST_NORM_MEAN)
        # Wartość czarnego tła w przestrzeni po normalizacji (zamiast 0.0, które daje jasnoszarą ramkę)
        bg_val = -mean_val / (std_val + 1e-9)

        # Definicja prostych, bezstratnych wariantów TTA w locie dla uodpornienia na przesunięcia granic CTC w wycinku
        b, c, h, w = crop_tensor.shape
        shift_px = min(3, max(1, w - 1))
        tta_views = [crop_tensor]

        # Widok 1: Przesunięcie w prawo o 3 px (kompensacja przesunięcia ramki CTC w lewo)
        shift_right = torch.nn.functional.pad(crop_tensor[:, :, :, :-shift_px], (shift_px, 0, 0, 0), mode='constant', value=bg_val)
        tta_views.append(shift_right)

        # Widok 2: Przesunięcie w lewo o 3 px (kompensacja przesunięcia ramki CTC w prawo)
        shift_left = torch.nn.functional.pad(crop_tensor[:, :, :, shift_px:], (0, shift_px, 0, 0), mode='constant', value=bg_val)
        tta_views.append(shift_left)

        # Widok 3: Lekkie zwężenie poziome do 90% szerokości (kompensacja zbyt szerokich wycinków CTC)
        narrow_w = max(4, int(w * 0.9))
        pad_l = (w - narrow_w) // 2
        pad_r = w - narrow_w - pad_l
        squeezed = torch.nn.functional.interpolate(crop_tensor, size=(h, narrow_w), mode='bilinear', align_corners=False)
        squeezed = torch.nn.functional.pad(squeezed, (pad_l, pad_r, 0, 0), mode='constant', value=bg_val)
        tta_views.append(squeezed)

        """ Przebieg główny (backbone + PrimaryCaps + routing) wykonujemy dokładnie raz dla 4 widoków TTA;
            próbkowanie MC Dropout powielamy wyłącznie dla lekkich głowic (decoder, certainty_head). """
        samples_per_view = max(1, int(mc_samples) // len(tta_views))
        tta_stack = torch.cat(tta_views, dim=0)
        tta_bs = tta_stack.size(0)

        def _match_batch(t, target_bs, is_vector=False):
            """ Dopasowuje rozmiar batcha metadanych do wszystkich widoków TTA. """
            if t is None or not torch.is_tensor(t):
                return t
            if is_vector and t.dim() == 1:
                t = t.unsqueeze(0)
            if t.dim() == 0:
                return t.unsqueeze(0).expand(target_bs)
            if t.size(0) == target_bs:
                return t
            if t.size(0) == 1:
                return t.expand((target_bs,) + (-1,) * (t.dim() - 1))
            raise ValueError(
                f"Niezgodny wymiar batcha metadanych w predict_char: oczekiwano 1 lub {target_bs}, otrzymano {tuple(t.shape)}."
            )

        with torch.no_grad():
            outputs = self.forward(
                tta_stack,
                word_context=_match_batch(word_context, tta_bs, is_vector=True),
                confidence=_match_batch(confidence, tta_bs, is_vector=False),
                crnn_probs=_match_batch(crnn_probs, tta_bs, is_vector=True),
                boundaries=_match_batch(boundaries, tta_bs, is_vector=True),
                force_dropout=(samples_per_view == 1),
                lang_id=_match_batch(lang_id, tta_bs, is_vector=False),
            )
            all_capsules = outputs["capsules"]

            # MSE rekonstrukcji jako wskaźnik wadliwego wycięcia (po sprowadzeniu wejścia do [0, 1])
            t_target = torch.nn.functional.interpolate(tta_stack, size=(32, 32), mode='bilinear', align_corners=False)
            t_target_norm = ((t_target * std_val) + mean_val).clamp(0.0, 1.0)
            if samples_per_view > 1:
                valid_norms = outputs["norms"].detach().clone()
                if self.num_classes > 1:
                    valid_norms[:, 0] = -1.0
                pred_indices = valid_norms.argmax(dim=-1)
                pred_v = all_capsules[torch.arange(tta_bs, device=all_capsules.device), pred_indices]
                pred_v_mc = pred_v.repeat(samples_per_view, 1)
                stochastic_v = func.dropout(pred_v_mc, p=self.dropout.p, training=True)
                certainty_in = func.dropout(pred_v_mc, p=self.dropout.p, training=True)
                reconstruction = self.decoder(stochastic_v)
                all_certainties = self.certainty_head(certainty_in)
                t_target_norm = t_target_norm.repeat(samples_per_view, 1, 1, 1)
            else:
                all_certainties = outputs["certainty"]
                reconstruction = outputs["reconstruction"]
            avg_recon_error = torch.nn.functional.mse_loss(reconstruction, t_target_norm, reduction='mean').item()

        """ Zamiast uśredniać gotowe prawdopodobieństwa, uśredniamy geometryczne wektory kapsułek.
            To uśrednia kierunki przestrzenne i uodparnia na rotację/przesunięcie w kadrze. """
        avg_capsules = all_capsules.mean(dim=0, keepdim=True)
        # Wyliczamy ostateczne normy z uśrednionego wektora przestrzennego i blokujemy token [blank] (indeks 0)
        avg_norms = torch.sqrt((avg_capsules ** 2).sum(dim=-1) + 1e-9).squeeze(0)
        valid_norms = avg_norms.clone()
        valid_norms[0] = 0.0
        selection_norms = valid_norms.clone()
        selection_norms[0] = -1.0
        winning_idx = int(selection_norms.argmax().item())
        winning_capsule_vector = avg_capsules[0, winning_idx, :]
        # Normalizacja sumy nieujemnych norm (bez [blank]) zamiast softmax
        avg_probs = valid_norms / (valid_norms.sum(dim=-1, keepdim=True) + 1e-9)
        avg_certainty = all_certainties.mean().item()
        # Wariancja epistemiczna z uśrednionych norm (z wykluczeniem [blank])
        epistemic_variance = torch.norm(all_capsules[..., 1:, :], dim=-1).var(dim=0, unbiased=False).mean().item()
        top_norms, _ = torch.topk(selection_norms, 2, dim=-1)
        entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-10))
        conf = top_norms[0].item() if top_norms.dim() == 1 else top_norms[0, 0].item()
        margin = (top_norms[0] - top_norms[1]).item() if top_norms.numel() > 1 else 0.0

        return {
            'char': encoder.decode(winning_idx),
            'confidence': conf,
            'margin': margin,
            'entropy': entropy.item() if isinstance(entropy, torch.Tensor) else entropy,
            'epistemic_unc': epistemic_variance,
            'capsnet_certainty': avg_certainty,
            'reconstruction_error': avg_recon_error,
            'capsule_embedding': winning_capsule_vector,
            'probs': avg_probs
        }


class CapsNetLoss(nn.Module):
    """ Łączy Uncertainty-Aware Margin Loss, rekonstrukcję BCE i kalibrację pewności. """
    def __init__(self, num_classes, reconstruction_weight=0.0, crnn_weights=None, smoothing=0.0):
        super().__init__()
        self.reconstruction_weight = float(reconstruction_weight)
        self.smoothing = float(smoothing)
        weights = (
            crnn_weights.detach().float().view(-1)
            if crnn_weights is not None
            else torch.ones(num_classes, dtype=torch.float32)
        )
        self.register_buffer("weights", weights)

    def forward(
        self,
        probs,
        labels,
        images=None,
        reconstructions=None,
        crnn_confidence=None,
        certainty_preds=None,
        source_quality_weight=None,
    ):
        if probs.size(-1) <= 1:
            return torch.tensor(0.0, device=probs.device, dtype=probs.dtype)
        char_norms = probs[:, 1:].float()
        num_char_classes = char_norms.size(-1)
        labels_long = labels.long()
        valid_mask = (labels_long >= 1) & (labels_long < probs.size(-1))

        # Obliczamy Margin Loss tylko dla poprawnych etykiet (ignorujemy token [blank] i niepoprawne indeksy)
        if valid_mask.any():
            # Wyciągamy tylko poprawne normy i etykiety, a następnie tworzymy one-hot encoding dla Margin Loss
            char_norms_v = char_norms[valid_mask]
            char_labels = labels_long[valid_mask] - 1
            one_hot = func.one_hot(char_labels, num_classes=num_char_classes).to(dtype=char_norms_v.dtype)

            # Na podstawie norm kapsułek obliczamy Margin Loss z uwzględnieniem wygładzania
            m_pos_t = 0.9 - (self.smoothing if self.smoothing > 0.0 else 0.0)
            m_neg_t = 0.1 + (0.5 * self.smoothing if self.smoothing > 0.0 else 0.0)
            m_pos = func.relu(m_pos_t - char_norms_v).pow(2)
            m_neg = func.relu(char_norms_v - m_neg_t).pow(2)
            lambda_val = 0.5 * (10.0 / num_char_classes)
            margin_loss = (one_hot * m_pos + lambda_val * (1.0 - one_hot) * m_neg).sum(dim=1)

            # Wagi klas z CRNN oraz wagi jakości źródła i pewności CRNN są stosowane do Margin Loss
            cw = self.weights.to(device=probs.device, dtype=margin_loss.dtype)
            if cw.numel() == probs.size(-1):
                cw = cw[1:]
            if cw.numel() == num_char_classes:
                margin_loss = margin_loss * cw[char_labels]

            # Wagi jakości źródła i pewności CRNN są stosowane do Margin Loss
            if source_quality_weight is not None:
                sq_w = source_quality_weight.view(-1).to(device=probs.device, dtype=margin_loss.dtype)
                if sq_w.numel() == probs.size(0):
                    margin_loss = margin_loss * sq_w[valid_mask]

            # Wagi pewności CRNN są stosowane do Margin Loss, aby wzmocnić sygnał gradientu dla bardziej pewnych predykcji
            if crnn_confidence is not None:
                crnn_c = crnn_confidence.view(-1).to(device=probs.device, dtype=margin_loss.dtype)
                if crnn_c.numel() == probs.size(0):
                    crnn_c = crnn_c[valid_mask]
                margin_loss = margin_loss * (2.0 - crnn_c.clamp(0.0, 1.0))
            total_loss = margin_loss.mean()
        else:
            total_loss = torch.tensor(0.0, device=probs.device, dtype=char_norms.dtype)

        """ Używamy BCE, tylko jeśli waga rekonstrukcji jest większa od zera i obrazy wejściowe oraz rekonstrukcje są dostępne,
            żeby wymusić zachowanie informacji o kształcie i położeniu znaku w wektorze kapsułki. """
        eps = 1e-6
        if self.reconstruction_weight > 0.0 and images is not None and reconstructions is not None:
            with torch.amp.autocast(images.device.type, enabled=False):
                target = func.interpolate(images.float(), size=reconstructions.shape[-2:], mode="bilinear", align_corners=False)
                target = (target * float(EMNIST_NORM_STD[0]) + float(EMNIST_NORM_MEAN[0])).clamp(0.0, 1.0)
                recon_loss = func.binary_cross_entropy(reconstructions.float().clamp(eps, 1.0 - eps), target)
            total_loss = total_loss + self.reconstruction_weight * recon_loss

        if certainty_preds is not None:
            with torch.no_grad():
                valid_probs = probs.detach().clone()
                if valid_probs.size(1) > 1:
                    valid_probs[:, 0] = -1.0
                correctness = (valid_probs.argmax(dim=1) == labels_long).float().unsqueeze(1)
            with torch.amp.autocast(certainty_preds.device.type, enabled=False):
                certainty_loss = func.binary_cross_entropy(certainty_preds.float().clamp(eps, 1.0 - eps), correctness)
            total_loss = total_loss + 0.5 * certainty_loss

        return total_loss

    
def _edge_erasing(img, *, p: float = 0.3, scale: tuple[float, float] = (0.04, 0.1), max_clip_px: int = 4, min_ink_w: int = 16, min_keep_ratio: float = 0.85, max_row_loss: float = 0.45, ink_thresh: float = 0.15):
    """ Symuluje zbyt ciasne pionowe cięcie CTC (lewa/prawa krawędź) z ochroną wąskich znaków i diakrytyków. """
    if torch.rand(1).item() >= p or img.ndim != 3:
        return img
    _, h, w = img.shape
    if h < 8 or w < min_ink_w:
        return img
    ink = img.amax(dim=0) > ink_thresh
    cols = torch.nonzero(ink.any(dim=0), as_tuple=False).squeeze(1)
    if cols.numel() < 2:
        return img
    x0, x1 = int(cols[0].item()), int(cols[-1].item())
    ink_w = x1 - x0 + 1
    if ink_w < min_ink_w:
        return img
    clip_w = max(1, min(max_clip_px, int(round(ink_w * torch.empty(1).uniform_(scale[0], scale[1]).item()))))
    if clip_w >= ink_w:
        return img
    is_left = torch.rand(1).item() < 0.5
    cut_l, cut_r = (x0, x0 + clip_w) if is_left else (x1 - clip_w + 1, x1 + 1)
    strip = ink[:, cut_l:cut_r]
    ink_total, ink_cut = float(ink.sum().item()), float(strip.sum().item())
    if ink_cut <= 0.0 or (ink_total - ink_cut) < min_keep_ratio * ink_total:
        return img
    row_cut = strip.sum(dim=1)
    has_cut = row_cut > 0
    if float((row_cut[has_cut].float() / ink.sum(dim=1)[has_cut].float().clamp_min(1.0)).max().item()) > max_row_loss:
        return img
    img_erased = img.clone()
    if is_left:
        img_erased[:, :, :cut_r] = 0.0
    else:
        img_erased[:, :, cut_l:] = 0.0
    return img_erased


def _neighbor_stroke_bleeding(img, *, p: float = 0.45, max_thickness: int = 3):
    """ Symuluje fragmenty sąsiednich liter na lewej lub prawej krawędzi wycinka CRNN. """
    if torch.rand(1).item() > p:
        return img
    out = img.clone()
    _, h, w = out.shape
    if h < 16 or w < 16:
        return out
    mode = int(torch.randint(0, 5, (1,)).item())
    for side in ([0, 1] if mode == 4 else [mode % 2]):
        y0 = int(torch.randint(4, max(5, h - 14), (1,)).item())
        stroke_h = int(torch.randint(10, max(11, min(36, h - y0)), (1,)).item())
        ys = torch.arange(y0, y0 + stroke_h, device=out.device, dtype=torch.long)
        base_x = float(torch.randint(0, 5, (1,)).item()) if side == 0 else float(torch.randint(w - 6, w - 1, (1,)).item())
        slope = float(torch.empty(1).uniform_(-0.22, 0.22).item())
        curve = float(torch.empty(1).uniform_(-0.008, 0.008).item())
        dy = ys.to(torch.float32) - (y0 + stroke_h * 0.5)
        xs = torch.round(base_x + slope * dy + curve * (dy ** 2)).long().clamp(0, w - 1)
        thick = int(torch.randint(1, max_thickness + 1, (1,)).item())
        ink_val = torch.tensor(float(torch.empty(1).uniform_(0.35, 0.92).item()), device=out.device, dtype=out.dtype)
        for dt in range(thick):
            x_idx = (xs + dt).clamp(0, w - 1)
            out[:, ys, x_idx] = torch.maximum(out[:, ys, x_idx], ink_val)
    return torch.clamp(out, 0.0, 1.0)


def _adaptive_stroke_thickness(img, *, p: float = 0.4, strength_range: tuple[float, float] = (0.2, 0.55)):
    """ Adaptacyjnie zmienia grubość kreski względem gęstości atramentu (chroni cienkie pismo przed erozją). """
    if torch.rand(1).item() > p:
        return img
    ink_density = (img > 0.15).float().mean().item()
    strength = torch.empty(1).uniform_(strength_range[0], strength_range[1]).item()
    if ink_density < 0.07:
        do_dilate = True
    elif ink_density > 0.22:
        do_dilate = False
    else:
        do_dilate = torch.rand(1).item() < 0.5
        strength *= 0.8
    if do_dilate:
        local_avg = func.avg_pool2d(img, kernel_size=3, stride=1, padding=1)
        clean_ink = torch.where(local_avg > 0.09, img, torch.zeros_like(img))
        morph = func.max_pool2d(clean_ink, kernel_size=3, stride=1, padding=1)
    else:
        morph = -func.max_pool2d(-img, kernel_size=3, stride=1, padding=1)
    return torch.clamp((1.0 - strength) * img + strength * morph, 0.0, 1.0)


def _faint_ink_aug(img, *, hm_s: float = 1.0):
    """ Symuluje słaby/przerywany tusz dla wejścia (C, H, W) float32 z potoku v2. """
    if not isinstance(img, torch.Tensor) or img.ndim != 3:
        return img
    x4 = img.as_subclass(torch.Tensor).unsqueeze(0).float().clamp(0.0, 1.0)
    dev, s = x4.device, float(hm_s)

    def _u(lo: float, hi: float) -> float:
        return float(torch.empty(1, device=dev).uniform_(lo, hi).item())

    orig_max = float(x4.max().item())
    eroded = -func.max_pool2d(-x4, kernel_size=3, stride=1, padding=1)
    alpha = _u(0.20, min(0.80, max(0.30, 0.55 * s)))
    out = ((1.0 - alpha) * x4 + alpha * eroded).clamp(0.0, 1.0).pow(_u(1.10, 1.10 + 0.70 * s))

    gh = int(torch.randint(3, 6, (1,), device=dev).item())
    gw = int(torch.randint(3, 6, (1,), device=dev).item())
    coarse = torch.empty((x4.shape[0], 1, gh, gw), dtype=torch.float32, device=dev).uniform_(max(0.15, 0.40 - 0.18 * s), 1.0)
    fade_mask = func.interpolate(coarse, size=x4.shape[-2:], mode="bilinear", align_corners=False)
    out = out * fade_mask * _u(max(0.30, 0.60 - 0.20 * s), 0.85)

    if orig_max > 0.05:
        cur_max = float(out.max().item())
        min_peak = min(orig_max, max(0.25, orig_max * 0.40))
        if 1e-4 < cur_max < min_peak:
            out = out * (min_peak / cur_max)
        elif cur_max <= 1e-4:
            out = x4 * 0.5
    return out.clamp(0.0, 1.0).squeeze(0)

def _clamp_unit_image(img):
        """ Ogranicza piksele do [0, 1]. """
        return img.clamp(0.0, 1.0)

def build_stage_transforms(hm_aug_scale: float = 1.0, pure_val_uncertainty: float | None = None) -> dict:
    """Buduje zestaw transformacji fazowych dla PURE, HARD_MINING i FINE_TUNE."""
    hm_s = float(np.clip(hm_aug_scale, 0.3, 1.5))

    def _pipe(augs: list, emnist_uint8: bool = False,
              pre_resize: list | None = None, clamp: bool = False):
        steps = [v2.ToImage()]
        if emnist_uint8:
            steps.append(v2.ToDtype(torch.uint8, scale=False))
        if pre_resize:
            steps += pre_resize
        steps += [
            v2.Resize(IMAGE_SIZE, interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            *augs,
        ]
        if clamp:
            steps.append(v2.Lambda(_clamp_unit_image))
        steps.append(v2.Normalize(mean=EMNIST_NORM_MEAN, std=EMNIST_NORM_STD))
        return v2.Compose(steps)

    def _profile(stroke=None, affine=None, persp=None, elastic=None,
                 bleed=None, blur=None, erase=None, noise=None, *, faint=None):
        """ Buduje listę augmentacji. Symuluje warianty pisma ręcznego i niedokładności wycinka CRNN,
            żeby CapsNet uodparniał się na: różną grubość i słabość kreski (stroke, faint), obrót,
            skalę, pochylenie i perspektywę (affine, persp), lokalne zniekształcenia kształtu (elastic),
            fragmenty sąsiednich liter i zbyt ciasne cięcie (bleed, erase), rozmycie i szum (blur, noise). """
        augs = []
        if stroke:
            augs.append(partial(_adaptive_stroke_thickness, p=stroke[0], strength_range=stroke[1]))
        if affine:
            augs.append(v2.RandomAffine(*affine, fill=0))
        if persp:
            augs.append(v2.RandomPerspective(*persp))
        if elastic:
            alpha, p, sigma = elastic
            augs.append(v2.RandomApply([v2.ElasticTransform(alpha=alpha, sigma=sigma)], p=p))
        if bleed:
            augs.append(partial(_neighbor_stroke_bleeding, p=bleed[0], max_thickness=bleed[1]))
        if blur:
            sigma_range, p = blur
            augs.append(v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=sigma_range)], p=p))
        if faint:
            augs.append(partial(_faint_ink_aug, hm_s=faint))
        if erase:
            augs.append(partial(_edge_erasing, p=erase[0], scale=erase[1]))
        if noise:
            augs.append(v2.GaussianNoise(mean=0.0, sigma=noise))
        return augs

    # Profile standardowe, dla Main, Fine-Tune i PURE, z różnymi poziomami augmentacji i losowości
    MAIN = _profile(
        stroke=(0.60, (0.20, 0.55)),
        affine=(12.0, (0.07, 0.07), (0.84, 1.12), 12.0),   # degrees, translate, scale, shear
        persp=(0.18, 0.30),
        elastic=(12.0, 0.30, 3.5),
        bleed=(0.40, 3),
        blur=((0.1, 1.2), 0.25),
        erase=(0.30, (0.02, 0.10)),
        noise=0.018,
    )
    FT = _profile(
        stroke=(0.45, (0.12, 0.40)),
        affine=(6.0, (0.10, 0.05), (0.88, 1.08), 6.0),
        persp=(0.12, 0.20),
        elastic=(8.0, 0.25, 3.2),
        bleed=(0.35, 3),
        erase=(0.25, (0.015, 0.08)),
        noise=0.014,
    )
    PURE_MAIN = _profile(
        stroke=(0.40, (0.12, 0.35)),
        affine=(5.0, (0.06, 0.05), (0.88, 1.08), 5.0),
        elastic=(8.0, 0.20, 3.2),
        bleed=(0.15, 2),
        erase=(0.10, (0.01, 0.04)),
        noise=0.012,
    )
    PURE_FT = _profile(
        stroke=(0.45, (0.12, 0.35)),
        affine=(4.0, (0.06, 0.04), (0.90, 1.06), 4.0),
        elastic=(6.5, 0.25, 3.0),
        bleed=(0.25, 2),
        erase=(0.15, (0.01, 0.04)),
        noise=0.012,
    )

    # 3 profile HARD_MINING uodparniające model na trudne przypadki: lekki, słaby tusz i przesadzony kształt
    HM_LIGHT = _profile(
        stroke=(min(0.55, 0.30 * hm_s), (0.08 * hm_s, min(0.32, max(0.14, 0.22 * hm_s)))),
        affine=(3.0 * hm_s, (0.04, 0.05), (0.92, 1.06), 3.5 * hm_s),
        elastic=(5.0 * hm_s, min(0.35, 0.15 * hm_s), 3.2),
        erase=(min(0.25, 0.10 * hm_s), (0.01, max(0.015, min(0.05, 0.03 * hm_s)))),
    )
    HM_FAINT = _profile(
        affine=(5.0 * hm_s, (0.06, 0.07), (0.86, 1.08), 6.0 * hm_s),
        blur=((0.15, 0.9), 0.35),
        bleed=(min(0.45, 0.25 * hm_s), 2),
        faint=hm_s,
        erase=(min(0.40, 0.20 * hm_s), (0.015, max(0.025, min(0.08, 0.05 * hm_s)))),
    )
    HM_SHAPE = _profile(
        stroke=(min(0.85, 0.55 * hm_s), (0.15 * hm_s, max(0.25, min(0.75, 0.55 * hm_s)))),
        affine=(9.0 * hm_s, (0.08, 0.09),
                (max(0.70, 0.80 - 0.05 * hm_s), min(1.22, 1.12 + 0.05 * hm_s)), 12.0 * hm_s),
        persp=(min(0.32, 0.22 * hm_s), min(0.65, 0.45 * hm_s)),
        elastic=(min(24.0, 16.0 * hm_s), min(0.85, 0.65 * hm_s), 3.0),
        bleed=(min(0.70, 0.40 * hm_s), 3),
        erase=(min(0.55, 0.25 * hm_s), (0.015, max(0.025, min(0.12, 0.08 * hm_s)))),
    )

    # Zwraca słownik transformacji dla różnych etapów treningu i walidacji, w tym PURE, HARD_MINING i FINE_TUNE
    return {
        "emnist_main": _pipe(MAIN, emnist_uint8=True,
                             pre_resize=[v2.RandomApply([v2.JPEG(quality=(40, 85))], p=0.20)]),
        "real_main":   _pipe(MAIN),
        "pure_main":   _pipe(PURE_MAIN, clamp=True),
        "emnist_ft":   _pipe(FT, emnist_uint8=True),
        "real_ft":     _pipe(FT),
        "pure_ft":     _pipe(PURE_FT, clamp=True),
        "hard_mining": v2.RandomChoice(
            [_pipe(HM_LIGHT, clamp=True), _pipe(HM_FAINT, clamp=True), _pipe(HM_SHAPE, clamp=True)],
            p=[0.25, 0.50, 0.25],
        ),
        "emnist_eval": _pipe([], emnist_uint8=True),
        "clean_eval":  _pipe([]),
    }


class DatasetSampling:
    """ Deterministyczne podziały trening/walidacja, ekstrakcja etykiet oraz składowanie zbalansowanych loaderów. """
    @staticmethod
    def _hard_split_indices(count, seed=3407):
        """ Deterministyczny podział próbek HARD na 90% treningowych i 10% walidacyjnych.
            Przy co najmniej dwóch próbkach oba zbiory są niepuste; przy jednej nie tworzymy walidacji. """
        if count <= 1:
            return list(range(count)), []
        train_len = max(1, min(count - 1, int(0.9 * count)))
        train, val = torch.utils.data.random_split(
            list(range(count)), [train_len, count - train_len],
            generator=torch.Generator().manual_seed(seed),
        )
        return list(train.indices), list(val.indices)

    @staticmethod
    def split_pure_train_val(
        full_ds_train,
        full_ds_val,
        seed: int = 3407,
        val_ratio: float = 0.1,
        balance_train: bool = False,
    ):
        """ Deterministyczny podział zbioru PURE na część treningową i walidacyjną. """
        if full_ds_train is None or len(full_ds_train) == 0:
            return None, None, [], []

        if len(full_ds_train) == 1:
            return full_ds_train, None, [0], []
        rng = random.Random(seed)
        raw_labels = _extract_dataset_labels(full_ds_train)
        indices_by_class = defaultdict(list)
        for idx, lbl in enumerate(raw_labels):
            indices_by_class[int(lbl)].append(idx)
        train_indices = []
        val_indices = []
        for lbl in sorted(indices_by_class.keys()):
            cls_indices = list(indices_by_class[lbl])
            rng.shuffle(cls_indices)
            if len(cls_indices) >= 2:
                n_val = max(1, min(len(cls_indices) - 1, int(round(val_ratio * len(cls_indices)))))
                val_indices.extend(cls_indices[:n_val])
                train_indices.extend(cls_indices[n_val:])
            else:
                train_indices.extend(cls_indices)

        if not val_indices and len(train_indices) > 1:
            val_indices.append(train_indices.pop())

        if balance_train and train_indices:
            train_counts = Counter(int(raw_labels[i]) for i in train_indices)
            max_cls_count = max(train_counts.values()) if train_counts else 1
            final_train_indices = []
            for idx in train_indices:
                cls_cnt = max(1, train_counts[int(raw_labels[idx])])
                repeat_factor = min(4, max(1, int(round((max_cls_count / cls_cnt) ** 0.5))))
                final_train_indices.extend([idx] * repeat_factor)
            rng.shuffle(final_train_indices)
        else:
            final_train_indices = list(train_indices)
            rng.shuffle(final_train_indices)
        ds_train = torch.utils.data.Subset(full_ds_train, final_train_indices) if final_train_indices else None
        ds_val = (
            torch.utils.data.Subset(full_ds_val, val_indices)
            if (full_ds_val is not None and len(val_indices) > 0)
            else None
        )
        return ds_train, ds_val, final_train_indices, val_indices

    @staticmethod
    def _extract_dataset_labels(dataset) -> np.ndarray:
        """ Ekstrahuje etykiety klas bez dekodowania obrazów i uruchamiania augmentacji. """
        curr = dataset

        if isinstance(curr, ConcatDataset):
            if not curr.datasets:
                return np.empty(0, dtype=np.int64)
            return np.concatenate([_extract_dataset_labels(sub_ds) for sub_ds in curr.datasets])

        if isinstance(curr, torch.utils.data.Subset):
            parent_labels = _extract_dataset_labels(curr.dataset)
            return parent_labels[np.asarray(curr.indices, dtype=np.int64)]

        if isinstance(curr, EMNISTWithContext):
            return curr.class_labels()

        if isinstance(curr, (PHSFDataset, PunctuationFolderDataset)):
            return np.array([int(lbl) for _, lbl in curr.samples], dtype=np.int64)

        if isinstance(curr, HardCharsDataset):
            return np.array([int(lbl) for _, _, lbl in curr.samples], dtype=np.int64)

        return np.array([int(curr[i][1]) for i in range(len(curr))], dtype=np.int64)

    @staticmethod
    def compute_class_balanced_weights(datasets_with_shares, num_classes: int, power: float = 0.5) -> list[float]:
        """ Łączy docelowe udziały zbiorów z wygładzoną odwrotnością częstości klas (1 / count**power). """
        active = [(ds, float(share)) for ds, share in datasets_with_shares if ds is not None and len(ds) > 0 and share > 0.0]
        if not active:
            return []
        total_share = sum(share for _, share in active)
        all_weights = []

        for ds, share in active:
            norm_share = share / total_share
            labels = _extract_dataset_labels(ds)
            # Nie pozwalamy błędnej etykiecie wskazać innej klasy lub wyjść poza tablicę wag.
            if np.any((labels < 0) | (labels >= num_classes)):
                raise ValueError("Etykiety zbioru są poza zakresem klas CapsNet.")
            counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
            counts = np.maximum(counts, 1.0)
            raw_w = 1.0 / np.power(counts[labels], power)
            raw_sum = float(raw_w.sum())
            scaled_w = raw_w * (norm_share / max(raw_sum, 1e-12))
            all_weights.extend(scaled_w.tolist())

        return all_weights


# Zgodność z dotychczasowymi importami i wywołaniami.
_hard_split_indices = DatasetSampling._hard_split_indices
split_pure_train_val = DatasetSampling.split_pure_train_val
_extract_dataset_labels = DatasetSampling._extract_dataset_labels
compute_class_balanced_weights = DatasetSampling.compute_class_balanced_weights

class TrainingPipeline:
    """ Obsługuje konfigurację optymalizatora, wznowienie checkpointów oraz fazy MAIN, FINE_TUNE i HARD_MINING. """
    @staticmethod
    def build_differential_param_groups(
        model: nn.Module,
        base_lr: float,
        weight_decay: float,
        backbone_lr_mult: float = 0.25,
        extra_params=None,
    ) -> list[dict]:
        """ Dzieli trenowalne parametry na 4 grupy: pełny LR dla kapsuł/routingu/głowic,
            niższy LR dla ekstraktora cech oraz zerowy weight_decay dla biasów i tensorów <= 1D. """
        safe_mult = float(np.clip(backbone_lr_mult, 0.05, 1.0))
        backbone_lr = float(base_lr) * safe_mult
        backbone_prefixes = ("stn.", "backbone.", "primary.", "primary_caps.", "feature_extractor.")
        head_decay, head_no_decay, backbone_decay, backbone_no_decay = [], [], [], []
        seen_param_ids = set()

        for raw_name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen_param_ids:
                continue
            seen_param_ids.add(id(param))
            clean_name = raw_name.removeprefix("_orig_mod.").removeprefix("module.")
            is_backbone = clean_name.startswith(backbone_prefixes)
            is_no_decay = (param.ndim <= 1) or clean_name.endswith(".bias")

            if is_backbone and is_no_decay:
                backbone_no_decay.append(param)
            elif is_backbone:
                backbone_decay.append(param)
            elif is_no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)

        if extra_params is not None:
            for param in extra_params:
                if not param.requires_grad or id(param) in seen_param_ids:
                    continue
                seen_param_ids.add(id(param))
                (head_no_decay if param.ndim <= 1 else head_decay).append(param)

        groups = (
            ("head_decay", head_decay, float(base_lr), float(weight_decay)),
            ("head_no_decay", head_no_decay, float(base_lr), 0.0),
            ("backbone_decay", backbone_decay, backbone_lr, float(weight_decay)),
            ("backbone_no_decay", backbone_no_decay, backbone_lr, 0.0),
        )
        return [
            dict(params=params, lr=group_lr, weight_decay=decay, group_name=name)
            for name, params, group_lr, decay in groups if params
        ]

    @staticmethod
    def _build_scheduler(optimizer, warmup_start_factor, warmup_steps, decay_steps, safe_eta_min):
        """ Tworzy harmonogram uczenia z liniowym rozgrzewaniem i kosinusoidalnym wygaszaniem. """
        warmup_sch = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=warmup_start_factor, end_factor=1.0, total_iters=warmup_steps
        )
        cosine_sch = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=decay_steps, eta_min=safe_eta_min)
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sch, cosine_sch], milestones=[warmup_steps]
        )

    @staticmethod
    def _compare_and_select_checkpoint(model, save_path: str, phase_name: str):
        """ Weryfikuje checkpoint bieżącej fazy względem najlepszego z poprzedniej fazy i zapisuje zwycięzcę do save_path. """
        curr_best_path = save_path.replace(".pth", f"_{phase_name.lower()}_best.pth")
        ft_best_path = save_path.replace(".pth", "_fine_tune_best.pth")
        main_best_path = save_path.replace(".pth", "_main_best.pth")
        prev_best_path = (
            main_best_path if phase_name == "FINE_TUNE"
            else (ft_best_path if os.path.exists(ft_best_path) else main_best_path) if phase_name == "HARD_MINING"
            else None
        )

        def _pair_score(prev_c, curr_c):
            w_pair = (0.45, 0.55) if phase_name == "FINE_TUNE" else (0.85, 0.15)
            for keys, weights in (
                (("pure_val_cer", "emnist_val_cer"), w_pair),
                (("pure_val_cer",), (1.0,)),
                (("emnist_val_cer",), (1.0,)),
            ):
                p_vals, c_vals = [prev_c.get(k) for k in keys], [curr_c.get(k) for k in keys]
                if all(v is not None and not isinstance(v, bool) for v in p_vals + c_vals):
                    return (
                        sum(w * float(v) for w, v in zip(weights, p_vals)),
                        sum(w * float(v) for w, v in zip(weights, c_vals)),
                    )
            return None, None

        prev_ckpt = (
            torch.load(prev_best_path, map_location="cpu", weights_only=False)
            if prev_best_path and os.path.exists(prev_best_path) else None
        )
        curr_ckpt = (
            torch.load(curr_best_path, map_location="cpu", weights_only=False)
            if os.path.exists(curr_best_path) else None
        )
        prev_ok = isinstance(prev_ckpt, dict) and "model_state" in prev_ckpt
        curr_ok = isinstance(curr_ckpt, dict) and "model_state" in curr_ckpt

        chosen_ckpt = None
        if prev_ok and curr_ok:
            prev_score, curr_score = _pair_score(prev_ckpt, curr_ckpt)
            keep_previous = (
                prev_score is not None
                and np.isfinite(prev_score)
                and (not np.isfinite(curr_score) or curr_score > prev_score + 1e-6)
            )
            chosen_ckpt = prev_ckpt if keep_previous else curr_ckpt
            if keep_previous:
                os.remove(curr_best_path)
                tqdm.write(
                    f"[{now()}] Faza {phase_name} pogorszyła metryki referencyjne — "
                    f"przywrócono {os.path.basename(prev_best_path)} do {os.path.basename(save_path)}."
                )
            else:
                tqdm.write(
                    f"[{now()}] Faza {phase_name} nie pogorszyła metryk referencyjnych — "
                    f"zachowano {os.path.basename(curr_best_path)} jako najlepszy."
                )
        elif curr_ok:
            chosen_ckpt = curr_ckpt
        elif prev_ok:
            chosen_ckpt = prev_ckpt

        if chosen_ckpt is not None:
            model.load_state_dict(chosen_ckpt["model_state"], strict=False)
            if save_path:
                torch.save(chosen_ckpt, save_path)
        del prev_ckpt, curr_ckpt, chosen_ckpt

    @staticmethod
    def _load_checkpoint(path, map_location="cpu", failed_paths=None):
        """ Próbuje wczytać checkpoint z obsługą wyjątków i logowaniem. """
        # Najpierw sprawdzamy, czy plik istnieje i nie jest pusty, aby uniknąć błędów przy torch.load
        if not path:
            return None
        try:
            if not os.path.isfile(path):
                return None
            if os.path.getsize(path) == 0:
                if failed_paths is not None:
                    failed_paths.add(path)
                tqdm.write(f"[{now()}] Pomijam pusty plik checkpointu (0 B): {os.path.basename(path)}")
                return None
            # Zwracamy wczytany checkpoint, mapując go na określone urządzenie (domyślnie CPU)
            return torch.load(path, map_location=map_location, weights_only=False)

        # Logujemy różne wyjątki, które mogą wystąpić podczas wczytywania checkpointu, i dodajemy ścieżkę do failed_paths, jeśli jest podana
        except MemoryError:
            raise
        except (FileNotFoundError, IsADirectoryError) as e:
            if failed_paths is not None:
                failed_paths.add(path)
            tqdm.write(f"[{now()}] Niedostępny plik checkpointu {os.path.basename(path)} ({type(e).__name__}): {e}")
        except PermissionError as e:
            if failed_paths is not None:
                failed_paths.add(path)
            tqdm.write(f"[{now()}] Brak uprawnień do odczytu {os.path.basename(path)} ({type(e).__name__}): {e}")
        except OSError as e:
            if failed_paths is not None:
                failed_paths.add(path)
            tqdm.write(f"[{now()}] Błąd I/O podczas odczytu {os.path.basename(path)} ({type(e).__name__}): {e}")
        except (ModuleNotFoundError, AttributeError, ValueError, TypeError) as e:
            if failed_paths is not None:
                failed_paths.add(path)
            tqdm.write(f"[{now()}] Niezgodny format serializacji {os.path.basename(path)} ({type(e).__name__}): {e}")
        except RuntimeError as e:
            if failed_paths is not None:
                failed_paths.add(path)
            tqdm.write(f"[{now()}] Błąd PyTorch przy odczycie {os.path.basename(path)} ({type(e).__name__}): {e}")
        return None

    @staticmethod
    def train_and_save(
        model,
        train_loader,
        val_loader,
        num_classes,
        device,
        epochs_to_run,
        save_path,
        zone_map,
        crnn_weights,
        num_iterations,
        lr,
        phase_name="MAIN",
        checkpoint_dict=None,
    ):
        """ Realizuje wieloetapowy proces uczenia i adaptacji modelu CapsNet w kaskadowym potoku HTR. """
        phase_name = str(phase_name).upper()
        for attr in ("loader_pure_val", "loader_hard_val"):
            if not hasattr(TrainingPipeline.train_and_save, attr):
                setattr(TrainingPipeline.train_and_save, attr, None)

        start_epoch, patience_counter = 0, 0
        max_patience = 5 if phase_name == "MAIN" else 4
        same_phase_ckpt = (
            isinstance(checkpoint_dict, dict)
            and str(checkpoint_dict.get("phase") or "").upper() == phase_name
        )
        best_val_cer = (
            float(checkpoint_dict["best_val_cer"])
            if same_phase_ckpt and checkpoint_dict.get("best_val_cer") is not None else 1.0
        )
        best_loss = (
            float(checkpoint_dict["best_loss"])
            if same_phase_ckpt and checkpoint_dict.get("best_loss") is not None else float("inf")
        )
        encoder = CharLabelEncoder()
        curr_best_path = save_path.replace(".pth", f"_{phase_name.lower()}_best.pth")

        # MAIN: czysta strata marginesowa; FINE_TUNE/HARD_MINING: lekka rekonstrukcja i kalibracja pewności
        recon_w, smooth = {"MAIN": (0.0, SMOOTHING), "FINE_TUNE": (0.08, 0.04)}.get(phase_name, (0.05, 0.04))
        criterion_char = CapsNetLoss(
            num_classes=num_classes,
            reconstruction_weight=recon_w,
            crnn_weights=crnn_weights,
            smoothing=smooth,
        ).to(device)
        criterion_zone = nn.CrossEntropyLoss().to(device)
        model.freeze_backbone() if phase_name == "HARD_MINING" else model.unfreeze_backbone()

        # Różnicowy LR (niższy dla ekstraktora cech) i harmonogram warmup + cosine
        bb_mult = 0.25 if phase_name == "MAIN" else 0.15
        param_groups = TrainingPipeline.build_differential_param_groups(
            model, lr, WEIGHT_DECAY, bb_mult, list(criterion_char.parameters())
        )
        steps_per_epoch = min(len(train_loader), STEPS_PER_EPOCH)
        updates_per_epoch = max(1, (steps_per_epoch + ACCUMULATION_STEPS - 1) // ACCUMULATION_STEPS)
        total_updates = max(1, epochs_to_run * updates_per_epoch)
        warmup_start_factor = 0.10
        warmup_steps = max(1, min(max(1, total_updates - 1), int(round(0.04 * total_updates))))
        decay_steps = max(1, total_updates - warmup_steps)
        safe_eta_min = min(1e-7, min(pg["lr"] for pg in param_groups) * 0.05)

        def _reset_opt_sched():
            opt = torch.optim.AdamW([dict(g) for g in param_groups], lr=lr, weight_decay=WEIGHT_DECAY)
            return opt, TrainingPipeline._build_scheduler(opt, warmup_start_factor, warmup_steps, decay_steps, safe_eta_min)

        optimizer, scheduler = _reset_opt_sched()
        if same_phase_ckpt:
            try:
                raw_epoch = checkpoint_dict.get("epoch")
                opt_state = checkpoint_dict.get("optimizer_state")
                if raw_epoch is None or int(raw_epoch) < 0 or not isinstance(opt_state, dict) or not opt_state:
                    raise ValueError("Nieprawidłowy epoch lub brak optimizer_state w checkpoincie.")
                optimizer.load_state_dict(opt_state)
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if torch.is_tensor(v):
                            state[k] = v.to(device)
                start_epoch = int(raw_epoch) + 1
                sched_state = checkpoint_dict.get("scheduler_state")
                loaded_sched = False
                if isinstance(sched_state, dict) and sched_state:
                    try:
                        scheduler.load_state_dict(sched_state)
                        loaded_sched = True
                    except (RuntimeError, KeyError, ValueError, TypeError):
                        pass
                if not loaded_sched:
                    for pg, orig_pg in zip(optimizer.param_groups, param_groups):
                        pg["lr"] = orig_pg["lr"]
                        pg.pop("initial_lr", None)
                    scheduler = TrainingPipeline._build_scheduler(
                        optimizer, warmup_start_factor, warmup_steps, decay_steps, safe_eta_min
                    )
                    for _ in range(min(start_epoch * updates_per_epoch, total_updates)):
                        scheduler.step()
                tqdm.write(
                    f"[{now()}] Wznowiono stan treningu ({phase_name}) od epoki {start_epoch + 1}/{epochs_to_run} "
                    f"(LR: {optimizer.param_groups[0]['lr']:.2e})."
                )
            except (RuntimeError, KeyError, ValueError, TypeError, AttributeError) as e:
                optimizer, scheduler = _reset_opt_sched()
                start_epoch, best_val_cer, best_loss = 0, 1.0, float("inf")
                tqdm.write(f"[{now()}] Reset stanu optymalizatora/schedulera. Błąd: {e}")

        amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        dropout_unlocked = phase_name != "MAIN" or start_epoch >= 2 or best_val_cer <= 0.15
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
        has_val_loader = val_loader is not None and len(val_loader) > 0
        emnist_class_mask = build_emnist_class_mask(encoder, num_classes, device) if has_val_loader else None

        def _optimizer_step():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prev_scale = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optimizer)
            scaler.update()
            if prev_scale is None:
                scheduler.step()
            else:
                new_scale = scaler.get_scale()
                if new_scale > 0.0 and new_scale >= prev_scale:
                    scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        epoch_bar = epoch_progress_bar(
            range(start_epoch, epochs_to_run),
            total_epochs=epochs_to_run,
            stage_name=f"CapsNet [{phase_name}]",
            initial=start_epoch,
        )

        for epoch in epoch_bar:
            epoch_bar.set_description_str(f"CapsNet [{phase_name}] | Epoka {epoch + 1}/{epochs_to_run}")
            model.train()
            if not dropout_unlocked and epoch >= 2:
                dropout_unlocked = True
                tqdm.write(f"[{now()}] Rozpoczęto 3. epokę MAIN — aktywacja Dropout.")
            model.set_dropout_state(dropout_unlocked)

            running_loss, actual_steps, pending_accum_steps = 0.0, 0, 0
            loop = tqdm(
                train_loader,
                desc=f"[{phase_name}] Epoka {epoch + 1}",
                total=steps_per_epoch,
                ncols=120,
                position=1,
                leave=False,
                disable=False,
            )
            optimizer.zero_grad(set_to_none=True)

            for i, batch in enumerate(loop):
                if i >= steps_per_epoch:
                    break
                batch_cuda = [b.to(device, non_blocking=True) if torch.is_tensor(b) else b for b in batch]
                inputs, labels, zones, boundaries, context_vecs, confs, *rest = batch_cuda
                crnn_p = rest[0] if rest else None
                lang_ids = rest[1] if len(rest) > 1 else None

                drop_ctx = True if phase_name in ("MAIN", "FINE_TUNE") else (torch.rand(1).item() < 0.75)
                model_ctx = None if drop_ctx else context_vecs
                model_confs = None if drop_ctx else confs
                model_crnn_p = None if drop_ctx else crnn_p

                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    outputs = model(
                        inputs,
                        labels,
                        word_context=model_ctx,
                        confidence=model_confs,
                        crnn_probs=model_crnn_p,
                        boundaries=boundaries,
                        num_iterations=num_iterations,
                        lang_id=lang_ids,
                    )
                probs = outputs["norms"].float()
                z_logits = outputs["z_logits"].float()

                sq_w = confs.float() if torch.is_tensor(confs) else confs
                if phase_name == "MAIN":
                    char_loss = criterion_char(probs, labels, source_quality_weight=sq_w)
                else:
                    recs = outputs["reconstruction"].float()
                    certainty_preds = outputs["certainty"].float()
                    crnn_conf = None
                    if phase_name == "HARD_MINING" and torch.is_tensor(crnn_p):
                        crnn_p_f32 = crnn_p.float()
                        has_crnn = crnn_p_f32.sum(dim=-1) > 0.5
                        if has_crnn.any():
                            safe_targets = labels.long().clamp(0, crnn_p_f32.size(1) - 1).unsqueeze(1)
                            target_prob = crnn_p_f32.gather(1, safe_targets).squeeze(1)
                            crnn_conf = torch.where(has_crnn, target_prob, torch.ones_like(target_prob))

                    char_loss = criterion_char(
                        probs,
                        labels,
                        images=inputs.float(),
                        reconstructions=recs,
                        crnn_confidence=crnn_conf,
                        certainty_preds=certainty_preds,
                        source_quality_weight=sq_w,
                    )

                zone_loss = criterion_zone(z_logits, zones.long())
                total_loss = char_loss + 0.1 * zone_loss
                loss = total_loss / ACCUMULATION_STEPS

                if not torch.isfinite(loss):
                    tqdm.write(
                        f"[{now()}] Ostrzeżenie ({phase_name}): niefinityczna strata (NaN/Inf) "
                        f"w kroku {i + 1} — pomijam batch i czyszczę akumulator gradientów."
                    )
                    optimizer.zero_grad(set_to_none=True)
                    pending_accum_steps = 0
                    continue
                scaler.scale(loss).backward()
                pending_accum_steps += 1

                if pending_accum_steps >= ACCUMULATION_STEPS:
                    _optimizer_step()
                    pending_accum_steps = 0
                step_loss = total_loss.item()
                running_loss += step_loss
                actual_steps += 1
                loop.set_postfix(loss=f"{step_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

            if pending_accum_steps > 0:
                _optimizer_step()
                pending_accum_steps = 0

            train_loss = running_loss / actual_steps if actual_steps > 0 else float("inf")

            metrics = {}
            pure_val_loader = TrainingPipeline.train_and_save.loader_pure_val
            hard_val_loader = TrainingPipeline.train_and_save.loader_hard_val
            if pure_val_loader is not None and len(pure_val_loader) > 0:
                metrics["Pure"] = _eval_pure_vision(
                    model, pure_val_loader, device, encoder,
                    num_iterations=num_iterations, max_steps=VAL_STEPS_LIMIT,
                )[0]
            if has_val_loader:
                metrics["EMNIST"] = _eval_pure_vision(
                    model, val_loader, device, encoder,
                    num_iterations=num_iterations, class_mask=emnist_class_mask, max_steps=VAL_STEPS_LIMIT,
                )[0]
            if phase_name == "HARD_MINING" and hard_val_loader is not None and len(hard_val_loader) > 0:
                metrics["Hard"] = _eval_pure_vision(
                    model, hard_val_loader, device, encoder,
                    num_iterations=num_iterations, max_steps=VAL_STEPS_LIMIT,
                )[0]

            pure_val = metrics.get("Pure")
            hard_val = metrics.get("Hard")
            emnist_val = metrics.get("EMNIST", 1.0)

            if not dropout_unlocked and emnist_val <= 0.15:
                dropout_unlocked = True
                tqdm.write(
                    f"[{now()}] Osiągnięto próg stabilności (EMNIST CER: {emnist_val * 100:.2f}% <= 15%). "
                    "Aktywacja Dropout od kolejnej epoki."
                )

            parts = [
                f"{lbl}: {metrics[k] * 100:.2f}%"
                for k, lbl in (("EMNIST", "EMNIST"), ("Pure", "PURE"), ("Hard", "HARD"))
                if metrics.get(k) is not None
            ]
            tqdm.write(f"[{now()}] WYNIKI EPOKI -> " + " | ".join(parts))

            cer_weights = {
                "MAIN": {("EMNIST", "Pure"): (0.70, 0.30)},
                "FINE_TUNE": {("EMNIST", "Pure"): (0.55, 0.45)},
                "HARD_MINING": {
                    ("EMNIST", "Pure", "Hard"): (0.10, 0.35, 0.55),
                    ("Pure", "Hard"): (0.40, 0.60),
                    ("EMNIST", "Hard"): (0.15, 0.85),
                    ("EMNIST", "Pure"): (0.15, 0.85),
                },
            }
            active = tuple(
                k for k in ("EMNIST", "Pure", "Hard")
                if metrics.get(k) is not None and (phase_name == "HARD_MINING" or k != "Hard")
            )
            if len(active) >= 2:
                weights = cer_weights.get(phase_name, cer_weights["MAIN"])[active]
                val_cer = sum(w * float(metrics[k]) for k, w in zip(active, weights))
            else:
                val_cer = float(metrics[active[0]]) if active else float(emnist_val)

            # Aktualizacja paska postępu epoki i logowanie metryk do MLflow, jeśli jest dostępny
            epoch_bar.set_postfix(loss=f"{train_loss:.4f}", cer=f"{val_cer * 100:.2f}%")
            if HAS_MLFLOW and mlflow is not None:
                # Logujemy metryki do MLflow z odpowiednim przesunięciem kroków dla każdej fazy, aby uniknąć konfliktów w numeracji epok
                phase_step_offset = {
                    "MAIN": 0,
                    "FINE_TUNE": int(MAIN_EPOCHS),
                    "HARD_MINING": int(MAIN_EPOCHS) + max(int(FINE_TUNE_EPOCHS), 12),
                }.get(phase_name, 0)
                mlflow_step = phase_step_offset + int(epoch)

                # Logujemy metryki CER, loss i LR do MLflow, jeśli są dostępne
                mlflow_metrics = {}
                for metric_name, metric_val in (
                    ("train_loss", train_loss),
                    ("val_cer", val_cer),
                    ("emnist_cer", emnist_val),
                    ("pure_cer", pure_val),
                    ("hard_cer", hard_val),
                    ("learning_rate", optimizer.param_groups[0]["lr"]),
                ):
                    # Obsługa przypadków, gdy metryka jest None lub typu bool, aby uniknąć błędów przy logowaniu do MLflow
                    if metric_val is None or isinstance(metric_val, bool):
                        continue
                    try:
                        metric_f = float(metric_val)
                    except (ValueError, TypeError):
                        continue

                    # Nieskończone lub NaN wartości są pomijane, aby uniknąć błędów przy logowaniu do MLflow
                    if np.isfinite(metric_f):
                        mlflow_metrics[metric_name] = metric_f

                # Po wszystkim, próbujemy zalogować metryki do MLflow i obsługujemy potencjalne wyjątki, w tym MemoryError i inne błędy logowania
                if mlflow_metrics:
                    try:
                        mlflow.log_metrics(mlflow_metrics, step=mlflow_step)
                    except MemoryError:
                        raise
                    except Exception as e:
                        tqdm.write(
                            f"[{now()}] Ostrzeżenie MLflow ({phase_name}, step={mlflow_step}) "
                            f"({type(e).__name__}): {e}"
                        )

            # Sprawdzamy, czy obecna strata treningowa i CER walidacji są lepsze od dotychczasowych rekordów i zapisujemy checkpoint, jeśli tak
            current_train_loss = float(train_loss)
            is_best = (val_cer < best_val_cer) or (
                abs(val_cer - best_val_cer) < 1e-6 and current_train_loss < best_loss
            )
            if is_best:
                best_loss = current_train_loss
                best_val_cer = val_cer
                ckpt_payload = {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "best_val_cer": best_val_cer,
                    "emnist_val_cer": float(emnist_val) if emnist_val is not None else None,
                    "pure_val_cer": float(pure_val) if pure_val is not None else None,
                    "hard_val_cer": float(hard_val) if hard_val is not None else None,
                    "phase": phase_name,
                    "epoch": epoch,
                }
                torch.save(ckpt_payload, curr_best_path)
                if phase_name == "MAIN":
                    torch.save(ckpt_payload, save_path)
                tqdm.write(f"[{now()}] Nowy rekord ({phase_name})! Loss: {best_loss:.4f} | CER: {best_val_cer * 100:.2f}%")
                sys.stdout.flush()
                patience_counter = 0
            else:
                # Jeśli nie ma poprawy, zwiększamy licznik cierpliwości i logujemy brak progresu
                patience_counter += 1
                tqdm.write(f"[{phase_name}] Brak poprawy Loss/CER ({patience_counter}/{max_patience}).")
                sys.stdout.flush()

            if patience_counter >= max_patience:
                # Jeśli brak poprawy utrzymuje się przez max_patience epok, przerywamy fazę treningu
                tqdm.write(f"[{now()}] Brak progresu przez {max_patience} epok. Przejście do następnej fazy.")
                break

            # Monitorujemy degradację CER i przerywamy fazę, jeśli nastąpi znaczny wzrost CER w stosunku do najlepszego rekordu
            cer_degradation = val_cer - best_val_cer
            if best_val_cer < 0.85 and cer_degradation >= 0.25 and (val_cer >= best_val_cer * 1.6 or val_cer >= 0.90):
                tqdm.write(
                    f"[{now()}] Wykryto zapaść treningu (CER wzrósł o {cer_degradation * 100:.2f} p.p. "
                    f"do {val_cer * 100:.2f}% przy rekordzie {best_val_cer * 100:.2f}%). Przerywam fazę {phase_name}."
                )
                sys.stdout.flush()
                break
            tqdm.write(f"[{now()}] Loss: {train_loss:.4f} | CER: {val_cer * 100:.2f}%")
            torch.save(
                {"model_state": model.state_dict(), "epoch": epoch, "phase": phase_name},
                save_path.replace(".pth", "_latest.pth"),
            )

        # Przywracamy bazowe wartości Dropout po wyjściu z pętli epok (niezbędne dla MC Dropout w predict_char)
        model.set_dropout_state(True)
        TrainingPipeline._compare_and_select_checkpoint(model, save_path, phase_name)

    @staticmethod
    def run_phase(phase_id, model, device, encoder, current_zone_map, test_loader, num_classes, flag_path):
        phase_cfg = {
            1: ("MAIN", MAIN_EPOCHS, INITIAL_LR, MAIN_WORKERS, 64000),
            2: ("FINE_TUNE", max(int(FINE_TUNE_EPOCHS), 12), float(FINE_TUNE_LR), FINE_WORKERS, None),
            3: ("HARD_MINING", HARD_MINING_EPOCHS, float(HARD_MINING_LR), HARD_WORKERS, None),
        }
        if phase_id not in phase_cfg:
            return

        phase_name, epochs, lr, workers, max_samples = phase_cfg[phase_id]
        save_path = os.path.join(CHECKPOINT_DIR, MODEL_NAME)

        # Tworzymy transformacje danych dla bieżącej fazy i zestawów walidacyjnych
        tfms = build_stage_transforms()
        e_tfm, r_tfm = (tfms["emnist_main"], tfms["real_main"]) if phase_id == 1 else (tfms["emnist_ft"], tfms["real_ft"])
        p_tfm = tfms.get("pure_main" if phase_id == 1 else "pure_ft", r_tfm)
        val_tfm = tfms["clean_eval"]

        # Dodajemy wagi dla znaków diakrytycznych, aby zwiększyć ich wpływ na stratę
        diac_w = torch.ones(num_classes, device=device, dtype=torch.float32)
        for ch in "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ":
            idx = encoder.char_to_idx.get(ch)
            if idx is not None and 0 <= int(idx) < num_classes:
                diac_w[int(idx)] = 1.5

        # Sprawdzamy, czy istnieją wcześniejsze checkpointy dla bieżącej fazy lub poprzednich faz
        curr_best_path = save_path.replace(".pth", f"_{phase_name.lower()}_best.pth")
        best_cands = {
            2: (save_path.replace(".pth", "_main_best.pth"),),
            3: (save_path.replace(".pth", "_fine_tune_best.pth"), save_path.replace(".pth", "_main_best.pth")),
        }
        failed_paths = set()

        def _safe_load_ckpt(path):
            """ Tutaj tylko delegacja do TrainingPipeline._load_checkpoint z obsługą failed_paths. """
            return TrainingPipeline._load_checkpoint(
                path, map_location="cpu", failed_paths=failed_paths
            )

        # Wybieramy checkpoint do wznowienia dla bieżącej fazy lub poprzednich faz
        ckpt, resumed, src_ckpt = {}, False, None
        legacy_save_fallback = False
        resume_cands = list(dict.fromkeys((curr_best_path, save_path)))
        for cand in resume_cands:
            # Dla każdego kandydata sprawdzamy, czy istnieje i czy zawiera poprawne wagi oraz zgodną fazę
            peek = _safe_load_ckpt(cand)
            if isinstance(peek, dict):
                cand_phase = peek.get("phase")
                raw_peek = peek.get("model_state") or peek.get("model_state_dict")
                has_weights = isinstance(raw_peek, dict) and len(raw_peek) > 0

                # Sprawdzamy, czy faza w checkpoincie odpowiada bieżącej fazie i czy zawiera wagi
                if cand_phase is not None and str(cand_phase).upper() == phase_name and has_weights:
                    ckpt, resumed, src_ckpt = peek, True, cand
                    tqdm.write(f"[{now()}] Wybrano checkpoint do wznowienia ({phase_name}): {os.path.basename(cand)}")
                    break

                # Jeśli checkpoint nie zawiera wagi lub faza nie pasuje, sprawdzamy, czy jest to zapis legacy dla fazy MAIN
                if cand == save_path and phase_id == 1 and cand_phase is None:
                    legacy_save_fallback = True
            del peek

        # Jeśli nie znaleziono odpowiedniego checkpointu, próbujemy znaleźć jeden z poprzednich faz
        if src_ckpt is None:
            fallback_cands = best_cands.get(phase_id, ())
            src_ckpt = next((p for p in fallback_cands if p not in failed_paths and os.path.isfile(p)), None)
            if src_ckpt is None and save_path not in failed_paths and os.path.isfile(save_path):
                if phase_id != 1 or legacy_save_fallback:
                    src_ckpt = save_path

        # Jeśli znaleziono checkpoint do wznowienia, ładujemy jego wagi i filtrujemy niezgodne klucze
        if src_ckpt and os.path.isfile(src_ckpt):
            loaded = ckpt if resumed else _safe_load_ckpt(src_ckpt)

            # Najpierw sprawdzamy, czy checkpoint zawiera poprawny state_dict i filtrujemy niezgodne klucze
            if loaded is not None:
                raw = None
                if isinstance(loaded, dict):
                    raw = loaded.get("model_state")
                    if not isinstance(raw, dict) or not raw:
                        raw = loaded.get("model_state_dict")
                    if not isinstance(raw, dict) or not raw:
                        if loaded and all(isinstance(k, str) and torch.is_tensor(v) for k, v in loaded.items()):
                            raw = loaded
                if isinstance(raw, dict) and raw:
                    sd = {
                        clean_k: v
                        for k, v in raw.items()
                        if isinstance(k, str)
                        and not (clean_k := k.removeprefix("_orig_mod.").removeprefix("module.")).startswith("fusion.prob_project.")
                    }
                    if sd:
                        try:
                            load_res = model.load_state_dict(sd, strict=False)
                            if load_res.missing_keys or load_res.unexpected_keys:
                                tqdm.write(
                                    f"[{now()}] Wczytano {os.path.basename(src_ckpt)} "
                                    f"(missing: {len(load_res.missing_keys)}, unexpected: {len(load_res.unexpected_keys)})."
                                )
                        except (RuntimeError, ValueError, TypeError, KeyError) as e:
                            tqdm.write(
                                f"[{now()}] Niezgodność wag w {os.path.basename(src_ckpt)} ({type(e).__name__}): {e}"
                            )
                            if resumed:
                                ckpt, resumed = {}, False
                    else:
                        tqdm.write(f"[{now()}] Brak zgodnych tensorów wag po filtrowaniu w {os.path.basename(src_ckpt)}.")
                        if resumed:
                            ckpt, resumed = {}, False
                else:
                    tqdm.write(f"[{now()}] Brak poprawnego state_dict w {os.path.basename(src_ckpt)}.")
                    if resumed:
                        ckpt, resumed = {}, False
            elif resumed:
                ckpt, resumed = {}, False
            loaded = None

        def _crnn_ds(case, tfm):
            """ Tworzy zestaw danych CRNN dla określonego przypadku (pure/hard_case) z transformacjami. """
            cache = getattr(TrainingPipeline.run_phase, "_crnn_samples_cache", None)
            if cache is None:
                cache = TrainingPipeline.run_phase._crnn_samples_cache = {}
            key = (os.path.normcase(os.path.abspath(CRNN_CUSTOM_SAMPLES)), case, tuple(encoder.char_list))
            ds = HardCharsDataset(
                CRNN_CUSTOM_SAMPLES, encoder, case, tfm,
                zone_map=current_zone_map, prevalidated_samples=cache.get(key),
            )
            if key not in cache and os.path.isdir(CRNN_CUSTOM_SAMPLES):
                cache[key] = list(ds.samples)
            return ds

        def _loader(shares, budget):
            """ Tworzy DataLoader z ważonym próbkowaniem dla podanych zestawów danych i udziałów wagowych. """
            active = [(ds, float(w)) for ds, w in shares if ds is not None and len(ds) > 0 and float(w) > 0.0]
            if not active:
                return None

            # Normalizujemy wagi udziałów i obliczamy wagi zbalansowane klasowo dla samplerów
            tot = max(sum(w for _, w in active), 1e-8)
            norm = [(ds, w / tot) for ds, w in active]
            weights = compute_class_balanced_weights(norm, num_classes=num_classes, power=0.5)
            comb = ConcatDataset([ds for ds, _ in norm])

            # Obliczamy rzeczywisty budżet próbkowania i ograniczamy go do pełnych batchy
            raw_budget = int(budget) if budget is not None else len(comb)
            if raw_budget <= 0:
                return None

            # Definiujemy liczbę kroków na epokę i ograniczamy liczbę próbek do pełnych batchy
            steps = int(STEPS_PER_EPOCH or 0)
            n = min(raw_budget, steps * BATCH_SIZE) if steps > 0 else raw_budget
            if n >= BATCH_SIZE:
                n = (n // BATCH_SIZE) * BATCH_SIZE

            # Tworzymy sampler ważonego losowania i DataLoader z odpowiednimi parametrami
            sampler = WeightedRandomSampler(weights, num_samples=max(1, n), replacement=True)
            return DataLoader(
                comb, batch_size=BATCH_SIZE, sampler=sampler, num_workers=workers,
                pin_memory=torch.cuda.is_available(), drop_last=(n >= BATCH_SIZE),
            )

        # Najpierw sprawdzamy EMNIST
        ds_e = None
        if os.path.exists(DATA_ROOT_EMNIST):
            if getattr(TrainingPipeline.run_phase, "_emnist_cache", None) is None:
                raw_e = datasets.EMNIST(root=DATA_ROOT_EMNIST, split="byclass", train=True, transform=None)
                TrainingPipeline.run_phase._emnist_cache = RAMCachedEMNIST(raw_e, encoder, current_zone_map, runtime_transform=e_tfm)
            else:
                TrainingPipeline.run_phase._emnist_cache.runtime_transform = e_tfm
            ds_e = TrainingPipeline.run_phase._emnist_cache

        ds_p_all = _crnn_ds("pure", r_tfm if phase_id == 3 else p_tfm)
        ds_p_va = _crnn_ds("pure", val_tfm)
        ds_p, ds_va, _, _ = split_pure_train_val(ds_p_all, ds_p_va, seed=3407, val_ratio=0.1, balance_train=False)
        TrainingPipeline.train_and_save.loader_pure_val = (
            DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            if ds_va is not None and len(ds_va) > 0 else None
        )
        TrainingPipeline.train_and_save.loader_hard_val = None

        extra_parts = [
            d for d in (
                PHSFDataset(PHSF_DATA_PATH, encoder, transform=r_tfm, zone_map=current_zone_map),
                PunctuationFolderDataset(DATA_ROOT_PUNCTUATION, encoder, current_zone_map, r_tfm),
            )
            if d is not None and len(d) > 0
        ]
        extra_ds = extra_parts[0] if len(extra_parts) == 1 else (ConcatDataset(extra_parts) if extra_parts else None)
        has_p = ds_p is not None and len(ds_p) > 0
        has_s = extra_ds is not None and len(extra_ds) > 0

        if phase_id == 1:
            w_s = 0.20 if has_s else 0.0
            w_p = (0.35 if has_s else 0.45) if has_p else 0.0
            loader = _loader([(ds_e, max(0.30, 1.0 - w_p - w_s)), (ds_p, w_p), (extra_ds, w_s)], max_samples)
            weights = diac_w
        elif phase_id == 2:
            w_s = 0.45 if has_s else 0.0
            w_p = (0.40 if has_s else 0.75) if has_p else 0.0
            if has_p and (w_p + w_s) > 0.90:
                sc = 0.90 / (w_p + w_s)
                w_p, w_s = w_p * sc, w_s * sc
            budget = min(24000, max(9600, len(ds_p_all) * 8)) if has_p else 25000
            w_e = max(0.10, 1.0 - w_p - w_s) if has_p else 1.0
            loader = _loader([(ds_e, w_e), (ds_p, w_p), (extra_ds, w_s)], budget)
            weights = diac_w
        else:
            ds_h_tr, ds_h_va = _crnn_ds("hard_case", tfms["hard_mining"]), _crnn_ds("hard_case", val_tfm)
            h_tr_i, h_va_i = _hard_split_indices(len(ds_h_tr))
            ds_h = torch.utils.data.Subset(ds_h_tr, h_tr_i) if h_va_i else (ds_h_tr if len(ds_h_tr) > 0 else None)
            TrainingPipeline.train_and_save.loader_hard_val = (
                DataLoader(torch.utils.data.Subset(ds_h_va, h_va_i), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
                if h_va_i else None
            )
            ds_tricky = _crnn_ds("tricky", r_tfm)
            has_h = ds_h is not None and len(ds_h) > 0
            has_tricky = ds_tricky is not None and len(ds_tricky) > 0
            hard_total = (len(ds_h) if has_h else 0) + (len(ds_tricky) if has_tricky else 0)
            budget = min(16000, max(4800, hard_total * 8))
            loader = (
                _loader(
                    [
                        (ds_e, 0.10),
                        (ds_h, 0.35 if has_h else 0.0),
                        (ds_tricky, 0.15 if has_tricky else 0.0),
                        (ds_p, 0.25 if has_p else 0.0),
                        (extra_ds, 0.15 if has_s else 0.0),
                    ],
                    budget,
                )
                if (has_h or has_tricky)
                else None
            )
            weights = torch.ones(num_classes, device=device, dtype=torch.float32)
            hard_indices = h_tr_i if h_va_i else range(len(ds_h_tr))
            for lbl_idx, _ in Counter(int(ds_h_tr.samples[i][2]) for i in hard_indices).most_common(20):
                if 0 <= lbl_idx < num_classes:
                    weights[lbl_idx] = 2.0
            weights[diac_w > 1.0] = weights[diac_w > 1.0].clamp_min(1.6)

        if loader is None:
            tqdm.write(f"[{now()}] Pominięto {phase_name} (brak danych).")
            return
        TrainingPipeline.train_and_save(
            model, loader, test_loader, num_classes, device, epochs,
            save_path, current_zone_map, weights, 3, lr, phase_name, ckpt,
        )
        flag_dir = os.path.dirname(flag_path)
        if flag_dir:
            os.makedirs(flag_dir, exist_ok=True)
        with open(flag_path, "w") as f:
            f.write("done")


# Zgodność z dotychczasowymi importami i wywołaniami
build_differential_param_groups = TrainingPipeline.build_differential_param_groups
_load_checkpoint = TrainingPipeline._load_checkpoint
train_and_save = TrainingPipeline.train_and_save
run_phase = TrainingPipeline.run_phase


def seed_everything(seed: int = 3407):
    """ Ustawia ziarna losowości; benchmark cuDNN może ograniczać pełną powtarzalność. """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Preferujemy wydajność cuDNN zamiast pełnej deterministyczności operacji GPU.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    tqdm.write(f'[{now()}] Ziarno losowości ustawione na: {seed}')


def _eval_pure_vision(
    model_eval,
    loader_eval,
    device,
    encoder,
    *,
    num_iterations=3,
    class_mask=None,
    max_steps=None,
    desc=None,
    empty_cer=1.0,
):
    """ Ewaluacja modelu wyłącznie z obrazu i granic stref; zwraca (CER, ACC w %). """
    if loader_eval is None or len(loader_eval) == 0:
        return empty_cer, 0.0
    model_eval.eval()
    iterator = tqdm(loader_eval, desc=desc, leave=False) if desc else loader_eval
    tot_cer, tot_acc, tot_cnt = 0.0, 0.0, 0

    with torch.no_grad():
        for j, batch in enumerate(iterator):
            if max_steps is not None and j >= max_steps:
                break
            b_cuda = [b.to(device) if torch.is_tensor(b) else b for b in batch]
            inp, tgt, _, bnd, *rest = b_cuda
            l_id = rest[3] if len(rest) > 3 else None
            scores = model_eval(
                inp, word_context=None, confidence=None, crnn_probs=None,
                boundaries=bnd, num_iterations=num_iterations, lang_id=l_id,
            )["norms"].clone()
            if scores.size(1) > 1:
                scores[:, 0] = -1.0
            if class_mask is not None:
                scores = scores.masked_fill(~class_mask.unsqueeze(0), -1.0)
            preds = torch.argmax(scores, dim=1).view(-1)
            tgt = tgt.view(-1)
            tot_acc += (preds == tgt).sum().item()
            tot_cer += calculate_cer(preds, tgt, encoder) * tgt.size(0)
            tot_cnt += tgt.size(0)

    return (tot_cer / tot_cnt, (tot_acc / tot_cnt) * 100.0) if tot_cnt > 0 else (empty_cer, 0.0)


if __name__ == "__main__":
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tqdm.write(f"[{now()}] Start systemu CapsNet. Urządzenie obliczeniowe: {str(device).upper()}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    # Inicjalizacja enkodera znaków i mapowania stref dla CapsNet
    encoder = CharLabelEncoder()
    num_classes = encoder.get_num_classes()
    current_zone_map = get_zone_mapping(encoder)
    # Inicjalizacja modelu CapsNet z odpowiednią liczbą klas i przeniesienie go na wybrane urządzenie
    model = CapsNet(num_classes).to(device)
    # Przyspieszenie operacji konwolucyjnych i mnożeń macierzowych bez modyfikacji grafu modelu
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    tqdm.write(f"[{now()}] Inicjalizacja połączenia ze zbiorem EMNIST.")
    datasets.EMNIST(root=DATA_ROOT_EMNIST, split='byclass', train=True, download=True)

    if not os.path.isdir(CRNN_CUSTOM_SAMPLES):
        tqdm.write(
            f"[{now()}] Folder bazowy {CRNN_CUSTOM_SAMPLES} nie istnieje. "
            f"Używam standardowej normalizacji EMNIST ({EMNIST_NORM_MEAN[0]:.4f}, {EMNIST_NORM_STD[0]:.4f})."
        )

    # Stały zbiór testowy z normalizacją EMNIST i czystymi wycinkami PURE/PHSF do oceny modelu po każdej epoce
    _eval_tfms = build_stage_transforms()
    emnist_test_transform = _eval_tfms["emnist_eval"]
    hard_test_transform = _eval_tfms["clean_eval"]
    # Deterministyczny, reprezentatywny podzbiór walidacyjny EMNIST
    ds_test_raw = datasets.EMNIST(
        root=DATA_ROOT_EMNIST,
        split="byclass",
        train=False,
        download=True,
        transform=None,
    )
    ds_test_full = EMNISTWithContext(ds_test_raw, encoder, current_zone_map,
                                      runtime_transform=emnist_test_transform, cache=False)

    # Ograniczenie liczby próbek walidacyjnych EMNIST do STEPS_LIMIT * BATCH_SIZE, jeśli ustawiono limit
    max_emnist_val_samples = (
        min(len(ds_test_full), int(VAL_STEPS_LIMIT) * int(BATCH_SIZE))
        if (VAL_STEPS_LIMIT is not None and int(VAL_STEPS_LIMIT) > 0)
        else len(ds_test_full)
    )
    if max_emnist_val_samples < len(ds_test_full):
        val_perm_gen = torch.Generator().manual_seed(3407)
        emnist_val_indices = torch.randperm(len(ds_test_full), generator=val_perm_gen)[:max_emnist_val_samples].tolist()
        ds_test_subset = torch.utils.data.Subset(ds_test_full, emnist_val_indices)
    else:
        ds_test_subset = ds_test_full

    # Zbiory zwracają jednolity format 8-elementowy, więc dodatkowy adapter nie jest potrzebny.
    test_loader = DataLoader(
        ds_test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    # Mapowanie flag
    flags = {
        1: os.path.join(CHECKPOINT_DIR, "completed_Sam_eMNIST.flag"),
        2: os.path.join(CHECKPOINT_DIR, "completed_Fine-tune+PURE.flag"),
        3: os.path.join(CHECKPOINT_DIR, "completed_Hard-mining_na_bledach_CRNN.flag")
    }
    best_cer = float('inf')
    final_save_path = os.path.join(CHECKPOINT_DIR, MODEL_NAME)

    """ Sprawdzamy, czy wymuszone jest pełne przetrenowanie modelu CapsNet poprzez zmienną środowiskową FORCE_CAPSNET_RETRAIN=1, 
        jest to przydatne, przy pełnym treningu od nowa. """
    force_full_retrain = os.getenv("FORCE_CAPSNET_RETRAIN", "0") == "1"
    phase_best_files = {
        1: final_save_path.replace(".pth", "_main_best.pth"),
        2: final_save_path.replace(".pth", "_fine_tune_best.pth"),
        3: final_save_path.replace(".pth", "_hard_mining_best.pth"),
    }
    # Próba odtworzenia głównego pliku wag z najlepszego checkpointu fazowego przed decyzją o pełnym resecie
    if not force_full_retrain and not os.path.exists(final_save_path):
        recovery_candidates = [
            phase_best_files[3],
            phase_best_files[2],
            phase_best_files[1],
            final_save_path.replace(".pth", "_latest.pth"),
        ]
        for cand_path in recovery_candidates:
            if os.path.exists(cand_path):
                try:
                    with open(cand_path, "rb") as f_src, open(final_save_path, "wb") as f_dst:
                        f_dst.write(f_src.read())
                    tqdm.write(
                        f"[{now()}] Odtworzono brakujący {os.path.basename(final_save_path)} "
                        f"z checkpointu {os.path.basename(cand_path)}."
                    )
                    break
                except OSError as e:
                    tqdm.write(f"[{now()}] Nie udało się odtworzyć {final_save_path} z {cand_path}: {e}")
    crnn_samples_newer = False
    if os.path.exists(final_save_path) and os.path.isdir(CRNN_CUSTOM_SAMPLES):
        ckpt_mtime = os.path.getmtime(final_save_path)
        latest_sample_mtime = 0.0
        has_any_sample = False
        for root_dir, _, file_names in os.walk(CRNN_CUSTOM_SAMPLES):
            for fname in file_names:
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".npz", ".pt", ".pth")):
                    fpath = os.path.join(root_dir, fname)
                    try:
                        fmtime = os.path.getmtime(fpath)
                        has_any_sample = True
                        if fmtime > latest_sample_mtime:
                            latest_sample_mtime = fmtime
                    except OSError:
                        continue
        crnn_samples_newer = has_any_sample and (latest_sample_mtime > (ckpt_mtime + 2.0))

    def _remove_checkpoints(paths):
        """ Usuwa wskazane flagi i checkpointy z logowaniem błędów I/O. """
        removed = []
        for target in paths:
            if os.path.exists(target):
                try:
                    os.remove(target)
                    removed.append(os.path.basename(target))
                except OSError as e:
                    tqdm.write(f"[{now()}] Nie udało się usunąć {target}: {e}")
        return removed

    # Pełny reset od fazy 1, lub reset faz 2-3 po eksporcie nowych wycinków CRNN.
    if not os.path.exists(final_save_path) or force_full_retrain:
        reset_targets = list(flags.values()) + list(phase_best_files.values()) + [
            final_save_path.replace(".pth", "_latest.pth")]
        if force_full_retrain:
            reset_targets.append(final_save_path)
        removed = _remove_checkpoints(reset_targets)
        if removed:
            tqdm.write(f"[{now()}] Reset pełnego treningu CapsNet — usunięto: {removed}.")
        start_phase = 1
    elif crnn_samples_newer:
        removed = _remove_checkpoints(target for phase in (2, 3) for target in (flags[phase], phase_best_files[phase]))
        tqdm.write(f"[{now()}] Wykryto nowe wycinki CRNN — reset faz 2-3: {removed}.")
        start_phase = 2 if os.path.exists(flags[1]) else 1
    else:
        # Wznawiamy od fazy następującej po ostatniej ukończonej.
        start_phase = 1 + max((phase for phase, path in flags.items() if os.path.exists(path)), default=0)

    # Uruchomienie pętli faz
    if start_phase <= 3:
        for phase_id in range(start_phase, 4):
            run_phase(phase_id, model, device, encoder, current_zone_map, test_loader, num_classes, flags[phase_id])
    else:
        tqdm.write(f"[{now()}] Wszystkie fazy treningu zostały już ukończone.")

    # Wczytanie najlepszego modelu zapisanego w CHECKPOINT_DIR
    if os.path.exists(final_save_path):
        try:
            tqdm.write(f"[{now()}] Wykryto istniejący model. Wczytywanie stanu.")
            checkpoint = _load_checkpoint(final_save_path, map_location=device)

            if checkpoint:
                if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
                    model.load_state_dict(checkpoint['model_state'], strict=False)
                    raw_best_cer = checkpoint.get('best_val_cer')
                    if raw_best_cer is None:
                        raw_best_cer = checkpoint.get('best_cer')
                    best_cer = float(raw_best_cer) if raw_best_cer is not None else float('inf')
                    tqdm.write(f"[{now()}] Wagi załadowane. Rekord CER do pobicia: {best_cer * 100:.2f}%")
                tqdm.write(f"[{now()}] Planowany INITIAL_LR dla tej fazy: {INITIAL_LR}")
        except Exception as e:
            tqdm.write(f"[{now()}] Nie udało się wczytać pliku: {e}")
            checkpoint = {}
    model.eval()

    # Ewaluacja na ogólnym zbiorze testowym EMNIST (filtr języka angielskiego: 62 klasy ASCII)
    tqdm.write(f"[{now()}] Testowanie na EMNIST (język angielski: 62 klasy ASCII).")
    emnist_en_chars = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

    def _emnist_en_language_hook(_module, _inputs, output):
        """ Maskuje klasy spoza angielskiego alfabetu i cyfr w ewaluacji EMNIST. """
        if not isinstance(output, dict) or "probs" not in output:
            return output
        probs = output["probs"]
        num_cls = probs.size(1)
        en_mask = torch.zeros((1, num_cls), dtype=torch.bool, device=probs.device)
        for cls_idx, ch in encoder.idx_to_char.items():
            if 0 <= cls_idx < num_cls and ch in emnist_en_chars:
                en_mask[0, cls_idx] = True
        masked_output = dict(output)
        masked_output["probs"] = probs * en_mask.to(probs.dtype)
        return masked_output

    # Rejestracja hooka dla filtrowania języka angielskiego w EMNIST, żeby model nie przewidywał polskich znaków w tym teście
    emnist_hook = model.register_forward_hook(_emnist_en_language_hook)
    try:
        # Próbujemy obliczyć CER i dokładność na zbiorze testowym EMNIST
        emnist_cer, emnist_acc, emnist_preds, emnist_labels = calculate_cer_on_hard_cases(
            model, test_loader, device, encoder, "EMNIST Test", return_predictions=True
        )
    finally:
        emnist_hook.remove()

    # Ładowanie zbiorów HardCharsDataset (wyłącznie wydzielona część walidacyjna 10%, bez wycieku próbek treningowych)
    final_hard_loader = None
    final_pure_loader = None
    hard_cer, hard_acc = None, None
    pure_cer, pure_acc = None, None

    def _pure_vision_eval(model_eval, loader_eval, desc_eval):
        """ Ewaluacja modelu na danym loaderze. """
        if loader_eval is None or len(loader_eval) == 0:
            return 0.0, 0.0
        model_eval.eval()
        tot_cer, tot_acc, tot_cnt = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in tqdm(loader_eval, desc=desc_eval, leave=False):
                b_cuda = [b.to(device) if torch.is_tensor(b) else b for b in batch]
                inp, tgt, _, bnd, *rest = b_cuda
                l_id = rest[3] if len(rest) > 3 else None
                out = model_eval(inp, word_context=None, confidence=None, crnn_probs=None, boundaries=bnd, lang_id=l_id)
                probs = out["probs"].clone()
                probs[:, 0] = -1.0
                preds = torch.argmax(probs, dim=1).view(-1)
                tgt = tgt.view(-1)
                tot_acc += (preds == tgt).sum().item()
                tot_cer += calculate_cer(preds, tgt, encoder) * tgt.size(0)
                tot_cnt += tgt.size(0)
        return (tot_cer / tot_cnt, (tot_acc / tot_cnt) * 100.0) if tot_cnt > 0 else (0.0, 0.0)

    # Jeśli istnieje folder z wycinkami CRNN, tworzymy zbiór walidacyjny dla wątpliwych przypadków i czystych wycinków
    if os.path.isdir(CRNN_CUSTOM_SAMPLES) and len(os.listdir(CRNN_CUSTOM_SAMPLES)) > 0:
        crnn_cache = getattr(run_phase, "_crnn_samples_cache", {})
        crnn_abs_dir = os.path.normcase(os.path.abspath(CRNN_CUSTOM_SAMPLES))
        encoder_key = tuple(encoder.char_list)
        ds_hard_all = HardCharsDataset(
            root_dir=CRNN_CUSTOM_SAMPLES,
            encoder=encoder,
            case_type="hard_case",
            transform=hard_test_transform,
            zone_map=current_zone_map,
            prevalidated_samples=crnn_cache.get((crnn_abs_dir, "hard_case", encoder_key)),
        )

        # Dzielimy zbiór wątpliwych przypadków bez wycieku danych
        if len(ds_hard_all) > 1:
            _, va_h_indices = _hard_split_indices(len(ds_hard_all))
            ds_hard_final = torch.utils.data.Subset(ds_hard_all, va_h_indices)
        else:
            ds_hard_final = None  # Pojedynczej próbki treningowej nie uznajemy za walidację.

        # Testowanie ostatecznych wyników
        if ds_hard_final is not None and len(ds_hard_final) > 0:
            final_hard_loader = DataLoader(ds_hard_final, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            tqdm.write(f"[{now()}] Testowanie na zbiorze walidacyjnym wątpliwych dla CRNN ({len(ds_hard_final)} próbek).")
            hard_cer, hard_acc = _pure_vision_eval(model, final_hard_loader, "Poprawa wątpliwości CRNN (VAL)")

        # To samo na PURE
        ds_pure_all = HardCharsDataset(
            root_dir=CRNN_CUSTOM_SAMPLES,
            encoder=encoder,
            case_type="pure",
            transform=hard_test_transform,
            zone_map=current_zone_map,
            prevalidated_samples=crnn_cache.get((crnn_abs_dir, "pure", encoder_key)),
        )
        _, ds_pure_final, _, _ = split_pure_train_val(
            ds_pure_all, ds_pure_all, seed=3407, val_ratio=0.1, balance_train=False
        )

        if ds_pure_final is not None and len(ds_pure_final) > 0:
            final_pure_loader = DataLoader(ds_pure_final, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            tqdm.write(f"[{now()}] Testowanie na zbiorze walidacyjnym czystych wycinków CRNN ({len(ds_pure_final)} próbek).")
            pure_cer, pure_acc = _pure_vision_eval(model, final_pure_loader, "Czyste wycinki CRNN (PURE VAL)")
    else:
        tqdm.write('Brak folderu wycinków CRNN lub brak w nim danych.')

    # Raport do konsoli i na dysk zawiera tę samą informację o wszystkich zbiorach.
    results = [("Zbiór EMNIST", "EMNIST", emnist_cer, emnist_acc),
               ("Zbiór czystych CRNN (PURE)", "Czyste (PURE)", pure_cer, pure_acc),
               ("Zbiór wątpliwych dla CRNN", "Problematyczne", hard_cer, hard_acc)]
    tqdm.write("RAPORT SKUTECZNOŚCI")
    with open(os.path.join(OUTPUT_ROOT, "final_results_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"Data raportu: {now()}\n")
        for console_name, file_name, cer, acc in results:
            if cer is None:
                perf = "brak niezależnych próbek walidacyjnych"
                tqdm.write(f" {console_name:<26} - {perf}")
                f.write(f" {file_name:<14} - {perf}\n")
            else:
                tqdm.write(f" {console_name:<26} - CER: {cer * 100:.2f}% | Celność: {acc:.2f}%")
                f.write(f" {file_name:<14} - CER: {cer * 100:.2f}%, ACC: {acc:.2f}%\n")
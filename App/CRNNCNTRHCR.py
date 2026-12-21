from tqdm import tqdm
import os
import time
import json
import gc
import re
import difflib
import getpass
from typing import Optional, cast, Any
import Levenshtein
import numpy as np
import cv2 as cv
import torch
import torch.nn.functional as func
from torchvision.transforms import v2
from collections import Counter
from torch import nn
from captum.attr import IntegratedGradients
from Models.TransformerDictionaryRefinement import TransformerRefiner
from Refinement.HybridBayesianActiveLearning import JointFeedbackFineTuner, FeedbackAugmentor
import onnxruntime as ort
from Preprocessing.Preprocessing import Preprocessing as ImagePreprocessor
import multiprocessing
multiprocessing.freeze_support()
from fpdf import FPDF
from Models.DeepCapsNetCharRecognition import CapsNet
from dotenv import load_dotenv
from Analisis.TextMetrics import calculate_cer
from pathlib import Path
import matplotlib.pyplot as plt
from skimage.filters import threshold_sauvola
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
try:
    from tkinter import Tk, filedialog, messagebox
except ImportError:
    Tk = None
    filedialog = None
    messagebox = None

now = lambda: time.strftime('%H:%M:%S')

load_dotenv()

HWR_CHECKPOINT_DIR = os.getenv("HWR_CHECKPOINT_DIR", "output_data/checkpoints/hwr")
HCR_CHECKPOINT_DIR = os.getenv("HCR_CHECKPOINT_DIR", "output_data/checkpoints/hcr")
TRANSFORMER_PATH = os.getenv("TRANSFORMER_CHECKPOINT_DIR", "output_data/checkpoints/transformer/byt5_htr_refiner_final")

CRNN_WEIGHTS = os.path.join(HWR_CHECKPOINT_DIR, "WordLevelResNetCRNN.pth")
CAPS_WEIGHTS = os.path.join(HCR_CHECKPOINT_DIR, "CharLevelCapsNet.pth")
SAMPLE_IMAGE = "test_page.png"

LC_TOKEN = "~"
LOW_CONFIDENCE_CHAR_LIMIT = 0.6
CHUNKS_SIZE = 8
SAVE_THRESHOLD = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Plik będzie ukryty w folderze domowym użytkownika
USER_HOME = Path.home()
CONFIG_FILE = USER_HOME / ".htr_workspace_config"


def get_base_directory():
    """Pobiera folder roboczy z środowiska, pliku konfiguracyjnego lub bezpiecznego fallbacku bez wymuszania GUI."""
    if os.path.exists('/.dockerenv'):
        return Path(os.getenv("BASE_DIR", "/app/Data"))

    env_data_dir = os.getenv("HTR_DATA_DIR")
    if env_data_dir and os.path.exists(env_data_dir):
        return Path(env_data_dir)

    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    raise ValueError("Plik konfiguracyjny jest pusty.")
                saved_path = Path(content)
                if saved_path.exists():
                    return saved_path
                tqdm.write(f'[{now()}] Ostrzeżenie: Folder {saved_path} już nie istnieje.')
        except (PermissionError, UnicodeDecodeError, ValueError, OSError) as e:
            tqdm.write(f'[{now()}] Błąd odczytu konfiguracji {CONFIG_FILE}: {e}')

    is_headless = (
        Tk is None
        or filedialog is None
        or (os.name != "nt" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))
    )
    if is_headless:
        cwd = Path.cwd()
        if (cwd / "Models").exists() or (cwd / "Data").exists():
            return cwd
        fallback = USER_HOME / "Documents" / "HTR_Projects"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    try:
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        current_user = getpass.getuser()
        tqdm.write(f'Witaj, {current_user}! Wybierz folder dla swoich projektów HTR.')
        selected_path = filedialog.askdirectory(title=f"Wybierz folder roboczy dla: {current_user}")
        root.destroy()
        if selected_path:
            base_dir = Path(selected_path)
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                f.write(str(base_dir))
            return base_dir
    except Exception as e:
        tqdm.write(f'[{now()}] Pominięto okno wyboru katalogu ({e}).')

    fallback = USER_HOME / "Documents" / "HTR_Projects"
    fallback.mkdir(parents=True, exist_ok=True)
    tqdm.write(f'Używam domyślnego folderu roboczego: {fallback}')
    return fallback


# Ścieżki
BASE_DIR = get_base_directory()
OUTPUT_BASE = BASE_DIR / "output_data"

# Dynamiczne definiowanie podfolderów
MATRIX_DIR = OUTPUT_BASE / "visual_debug_output"
MATRIX_FILE = MATRIX_DIR / "sequence_confusion.json"
TRANSFORMER_MODEL_PATH = OUTPUT_BASE / "checkpoints" / "transformer"
CRNN_WEIGHTS_PATH = OUTPUT_BASE / "checkpoints" / "hwr" / "WordLevelResNetCRNN.pth"
CAPS_WEIGHTS_PATH = OUTPUT_BASE / "checkpoints" / "hcr" / "CharLevelCapsNet.pth"
LOG_DIR = OUTPUT_BASE / "logs"

# Tworzenie struktury, na wszelki wypadek
folders = [
    MATRIX_DIR,
    TRANSFORMER_MODEL_PATH,
    CRNN_WEIGHTS_PATH.parent,
    CAPS_WEIGHTS_PATH.parent,
    LOG_DIR
]

for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)

tqdm.write(f"[{time.strftime('%H:%M:%S')}] Zalogowano: {getpass.getuser()}")
tqdm.write(f"[{time.strftime('%H:%M:%S')}] Folder roboczy: {BASE_DIR}")


class ConfusionMatrixLoader:
    @staticmethod
    def load_dynamic_pairs(encoder, top_k=5):
        npy_path = os.path.join(MATRIX_DIR, "confusion_matrix.npy")
        confusion_map = {}
        if not os.path.exists(npy_path):
            return confusion_map
        matrix = np.load(npy_path)
        for i in range(matrix.shape[0]):
            row = matrix[i].copy()
            row[i] = 0
            top_indices = np.argsort(row)[-top_k:]
            true_char = encoder.decode(i)
            confusion_map[true_char] = {encoder.decode(idx) for idx in top_indices if row[idx] > 0}
        return confusion_map


class GeometryCorrector:
    def __init__(self, threshold_value=127):
        self.thresh_val = threshold_value

    @staticmethod
    def _to_numpy(tensor_or_np):
        if hasattr(tensor_or_np, 'cpu'):
            img = tensor_or_np.cpu().numpy().squeeze()
            img = ((img - img.min()) / (img.max() - img.min() + 1e-5) * 255).astype(np.uint8)
        else:
            img = tensor_or_np.astype(np.uint8)
        return img

    def refine_chars(self, text, img_tensor):
        if not text or len(text) == 0: return text
        img = self._to_numpy(img_tensor)
        _, binary = cv.threshold(img, self.thresh_val, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
        contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        # Pobieramy wszystkie bounding boxy i sortujemy od lewej do prawej
        boxes = sorted([cv.boundingRect(c) for c in contours], key=lambda b: b[0])
        if not boxes: return text

        # Łączymy boxy zachodzące na siebie w poziomie (np. kropka + rdzeń 'i')
        merged_boxes = []
        for b in boxes:
            if not merged_boxes:
                merged_boxes.append(list(b))
            else:
                last_b = merged_boxes[-1]
                # Jeśli aktualny box zaczyna się tam, gdzie trwa jeszcze poprzedni (plus mały margines błędu)
                if b[0] <= last_b[0] + last_b[2] + 2:
                    new_x = min(last_b[0], b[0])
                    new_y = min(last_b[1], b[1])
                    new_w = max(last_b[0] + last_b[2], b[0] + b[2]) - new_x
                    new_h = max(last_b[1] + last_b[3], b[1] + b[3]) - new_y
                    merged_boxes[-1] = [new_x, new_y, new_w, new_h]
                else:
                    merged_boxes.append(list(b))

        # Jeśli liczba fizycznych znaków nie pasuje do tekstu, ufamy sieciom neuronowym
        if len(merged_boxes) != len(text):
            return text

        img_h = img.shape[0]
        refined_chars = list(text)

        # Badamy proporcje złączonych, pewnych elementów
        for i in range(len(refined_chars)):
            _, y, _, h = merged_boxes[i]
            rel_h = h / img_h
            rel_cy = (y + (h / 2)) / img_h
            char = refined_chars[i]

            # Sieć dała interpunkcję, ale fizycznie to wysoki znak
            if char in {',', '.', "'", '"', '`', ':', ';'} and rel_h > 0.45:
                char = "l"

            # Sieć dała pionową literę, ale fizycznie to mała plamka
            elif char in {'l', 'i', 'I', 't'} and rel_h < 0.35:
                char = "'" if rel_cy < 0.4 else "."

            refined_chars[i] = char

        return "".join(refined_chars)


class DubiousRegionSelector:
    """ Daje drugie spojrzenie CapsNet przed ewentualnym zastosowaniem słownika do poprawy. """
    def __init__(self, char_list, matrix_dir):
        # Przekazujemy tylko znaki, które nie są [blank], aby uniknąć błędów w mapowaniu
        clean_chars = [c for c in char_list if c != '[blank]']
        self.idx_to_char = {i + 1: c for i, c in enumerate(clean_chars)}
        self.danger_zones = {}

        # Wyznaczamy strefy ryzyka na podstawie macierzy pomyłek, jeśli istnieje
        if matrix_dir is not None:
            self.matrix_path = os.path.join(matrix_dir, "confusion_matrix.npy")
            if os.path.exists(self.matrix_path):
                matrix = np.load(self.matrix_path)
                has_blank_row = matrix.shape[0] == len(self.idx_to_char) + 1
                for char_idx in self.idx_to_char:
                    matrix_idx = char_idx if has_blank_row else char_idx - 1
                    if matrix_idx < 0 or matrix_idx >= matrix.shape[0]:
                        continue
                    row = matrix[matrix_idx]
                    total = row.sum()
                    self.danger_zones[char_idx] = (
                        total - row[matrix_idx]
                    ) / (total + 1e-6)
        else:
            self.matrix_path = None

    @staticmethod
    def estimate_uncertainty_mc(model, image_tensor, steps=64):
        """ Oblicza niepewność bayesowską przez wielokrotne przejścia w trybie aktywnego Dropoutu. """
        model.eval()

        # Wymuszamy działanie warstw Dropout nawet w trybie eval
        for m in model.modules():
            if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
                m.train()

        # Zapisujemy prawdopodobieństwa predykcji poprzedników, do porównania wariancji
        device_type = image_tensor.device.type
        outputs = []
        with torch.no_grad():
            for _ in range(steps):
                with torch.amp.autocast(device_type=device_type, enabled=(device_type == 'cuda')):
                    out = model(image_tensor)
                    logits = out[0] if isinstance(out, tuple) else out

                    # Zamiana log_probs na prawdopodobieństwa
                    probs = torch.softmax(logits, dim=-1)
                    outputs.append(probs)

        # Przywracamy model do pełnego trybu eval
        model.eval()

        # Składamy wyniki
        all_probs = torch.stack(outputs)
        
        # Średnie prawdopodobieństwo (lepsza opinia niż z pojedynczego przejścia)
        mean_probs = torch.mean(all_probs, dim=0)
        if mean_probs.dim() == 3 and mean_probs.size(1) == 1:
            mean_probs = mean_probs.squeeze(1)

        # Obliczamy wariancję między przejściami
        variance_map = torch.var(all_probs, dim=0)

        # Redukujemy do wektora niepewności na krok czasowy (uśrednionego)
        uncertainty_per_timestep = variance_map.mean(dim=(1, 2))

        return uncertainty_per_timestep, variance_map, mean_probs

    def select_crop_groups(self, crnn_probs, image_tensor, model_ref=None, intensive=False):
        """ Główna logika selekcji trudnych regionów. Zoptymalizowana pod kątem precyzji bayesowskiej i statystycznego ryzyka (Confusion Matrix). """
        # Przygotowujemy softmax, aby operować na prawdopodobieństwach
        probs = torch.softmax(crnn_probs, dim=-1)
        top1_p, top1_idx = torch.max(probs, dim=-1)
        top2_p, _ = torch.topk(probs, k=2, dim=-1)

        simple_punctuation = {".", ",", "'", '"'}

        raw_img = image_tensor.detach().cpu().numpy().squeeze()
        if raw_img.min() < -1.05:
            img_01 = np.clip((raw_img * 0.2259) + 0.8491, 0.0, 1.0)
        else:
            img_01 = np.clip((raw_img * 0.5) + 0.5, 0.0, 1.0)
        img_np = (img_01 * 255).astype(np.uint8)

        width, steps = image_tensor.shape[-1], crnn_probs.shape[0]
        stride = width / max(steps, 1)
        candidates = []

        margin_threshold = 0.60 if intensive else 0.50

        # Estymacja niepewności MC Dropout (Epistemic Uncertainty)
        uncertainty_map, mc_mean_probs = None, None
        
        # Wektory marginesów między najlepszą a drugą opcją. Niski margines oznacza, że model jest niepewny co do wyboru.
        margins = (top1_p - top2_p[:, 1])
        min_margin = margins.min().item()

        if model_ref and min_margin < margin_threshold:
            """ Przy trybie nocnym wykonujemy więcej przejść, aby uzyskać stabilniejszą estymację niepewności, kosztem czasu.
                Przy normalnym trybie wystarczy mniej przejść, aby szybko zidentyfikować najbardziej niepewne znaki. """
            steps_count = 64 if intensive else 16
            img_4d = image_tensor.unsqueeze(0) if image_tensor.dim() == 3 else image_tensor
            uncertainty_map, _, mc_mean_probs = self.estimate_uncertainty_mc(model_ref, img_4d, steps=steps_count)

        if uncertainty_map is not None:
            adaptive_threshold = uncertainty_map.mean() + 1.5 * uncertainty_map.std()
            absolute_floor = 0.005
        else:
            adaptive_threshold, absolute_floor = 1.0, 1.0

        for t in range(steps):
            char_idx = top1_idx[t].item()
            char_str = self.idx_to_char.get(char_idx, "")

            # Bezwzględny skip tylko dla małej interpunkcji
            if char_str in simple_punctuation:
                continue

            margin = margins[t].item()

            is_uncertain_mc = False
            if uncertainty_map is not None:
                is_uncertain_mc = uncertainty_map[t].item() > adaptive_threshold or uncertainty_map[t].item() > absolute_floor

            # Pobieramy statystyczne ryzyko pomyłki dla tego konkretnego znaku z macierzy pomyłek
            char_danger_rate = self.danger_zones.get(char_idx, 0.0)
            
            # Wymuszamy sprawdzenie przez CapsNet, jeśli znak historycznie mylił się w więcej niż 10% przypadków
            is_historically_dangerous = char_danger_rate > 0.1

            # Często mylone lub blisko siebie w pewnościach poprzedników lub niepewność modelu
            if is_historically_dangerous or margin < margin_threshold or is_uncertain_mc:
                center_x = (t + 0.5) * stride

                # W takich przypadkach wykonujemy analizę VPP z użyciem Agenta Kognitywnego
                ink_map = 255 - img_np
                vpp = np.sum(ink_map, axis=0)
                search_win = int(stride * 1.5)

                # Wyznaczamy region do przeszukania w poziomie, aby znaleźć najbliższą przerwę w linii
                start_x = max(0, int(center_x - search_win))
                end_x = min(width, int(center_x + search_win))
                search_region = vpp[start_x:end_x]

                # Jeśli nie ma przerw, wybieramy środek regionu lub najciemniejsze miejsce
                empty_spaces = np.where(search_region <= 15)[0]
                if len(empty_spaces) > 0:
                    closest_gap = start_x + empty_spaces[len(empty_spaces) // 2]
                else:
                    closest_gap = start_x + np.argmin(search_region) if len(search_region) > 0 else int(center_x)

                # Ustalamy okno wokół znalezionej przerwy, aby przekazać do CapsNet
                window_size = 24
                x1 = int(max(0, closest_gap - window_size))
                x2 = int(min(width, closest_gap + window_size))

                """ Dodajemy do listy kandydatów do dalszej analizy, z pełną informacją o niepewności, wyznaczonym punkcie przerwy
                    między znakami i informacją, czy znak został wymuszony do analizy na podstawie historycznego ryzyka. """
                candidates.append({
                    'timestep': t,
                    'x1': x1,
                    'x2': x2,
                    'closest_gap': closest_gap,
                    'uncertainty_val': float(uncertainty_map[t]) if uncertainty_map is not None else 0.0,
                    'is_forced': is_historically_dangerous
                })

        # Grupowanie i przekazanie do CapsNet
        if steps > 0:
            routed_percentage = (len(candidates) / steps) * 100
            tqdm.write(f'Przekazano {len(candidates)}/{steps} znaków ({routed_percentage:.1f}%) do CapsNet.')

        return self._group_candidates(candidates), mc_mean_probs

    @staticmethod
    def _find_peaks_adaptive(word_image, char_type='letter'):
        h, w = word_image.shape
        # Jeśli podejrzewamy interpunkcję dolną
        if char_type == 'bottom_punctuation':
            y_s, y_e = int(h * 0.7), h
        # Jeśli górną
        elif char_type == 'top_punctuation':
            y_s, y_e = 0, int(h * 0.3)
        else:
            y_s, y_e = int(h * 0.3), int(h * 0.7)

        strip = word_image[y_s:y_e, :]
        v_proj = np.sum(strip == 0, axis=0)
        return np.where(v_proj == 0)[0]

    @staticmethod
    def _group_candidates(candidates):
        if not candidates: return []
        candidates.sort(key=lambda x: x['timestep'])
        groups, current_group = [], [candidates[0]]
        for i in range(1, len(candidates)):
            if candidates[i]['timestep'] - current_group[-1]['timestep'] <= 2:
                current_group.append(candidates[i])
            else:
                groups.append(current_group)
                current_group = [candidates[i]]
        groups.append(current_group)
        return groups

    @staticmethod
    def _find_peaks_in_middle_zone(word_image):
        h, w = word_image.shape
        y_s, y_e = int(h * 0.3), int(h * 0.7)
        mid_strip = word_image[y_s:y_e, :]
        v_proj = np.sum(mid_strip == 0, axis=0)
        return np.where(v_proj == 0)[0]


def update_smart_matrix(matrix, char_to_idx, true_text, pred_text):
    """ Inteligentna aktualizacja macierzy. Ignoruje przesunięcia (spacje/rozcięcia),
    skupiając się na błędach substytucji (zamiany znaku na znak). """
    if not true_text or not pred_text: return

    # SequenceMatcher znajduje najlepsze dopasowanie mimo "dziur"
    matcher = difflib.SequenceMatcher(None, true_text, pred_text)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'replace':
            # To nas interesuje: Znak X został odczytany jako Y
            t_chunk = true_text[i1:i2]
            p_chunk = pred_text[j1:j2]

            # Iterujemy po parach (zakładamy, że długość błędu jest podobna)
            for tc, pc in zip(t_chunk, p_chunk):
                if tc in char_to_idx and pc in char_to_idx:
                    matrix[char_to_idx[tc], char_to_idx[pc]] += 1


class VisualExplainer:
    """ Tłumaczy atrybuty modelu na obrazki, aby ułatwić interpretację wyników. """
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.ig = IntegratedGradients(self.forward_wrapper)

    def forward_wrapper(self, inputs, word_context=None):
        # Wrapper, ponieważ CapsNet zwraca słownik, a Captum oczekuje Tensorów
        outputs = self.model(inputs, word_context=word_context)
        return outputs["norms"]

    def explain(self, img_tensor, context_vector, target_class_idx):
        """ Generuje mapę atrybucji dla konkretnej klasy. """
        # inputs musi mieć gradient
        img_tensor.requires_grad = True

        # Obliczanie atrybucji
        attributions = self.ig.attribute(
            img_tensor,
            additional_forward_args=(context_vector,),
            target=target_class_idx,
            n_steps=20  # Im więcej kroków, tym dokładniejsza mapa, ale zależy nam na szybkości
        )

        return attributions.squeeze().cpu().detach().numpy()

    @staticmethod
    def plot_explanation(img_tensor, attributions, char_label, save_path):
        """ Nakłada mapę ciepła na oryginalny obrazek. """
        img = img_tensor.squeeze().cpu().detach().numpy()

        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title(f"Oryginał: {char_label}")
        plt.imshow(img, cmap='gray')

        plt.subplot(1, 2, 2)
        plt.title("Istotność pikseli")
        # Nakładamy mapę atrybucji
        plt.imshow(attributions, cmap='hot')
        plt.colorbar()

        plt.savefig(save_path)
        plt.close()


class UncertaintyGatingAgent:
    """ Agent Gatingowy, który monitoruje niepewność i podejmuje decyzję o routowaniu próbek do
        podsieci CapsNet oraz zarządzaniu TTA. """
    def __init__(self, capsnet_model, encoder, entropy_threshold=0.59, device='cuda'):
        self.capsnet = capsnet_model
        self.encoder = encoder
        self.threshold = entropy_threshold
        self.device = device
        
        self.user_crop_tta = v2.Compose([
            v2.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=1.0),
            v2.RandomApply([v2.ElasticTransform(alpha=15.0, sigma=2.0)], p=0.5)
        ])

    def route_and_predict(self, crnn_probs: torch.Tensor, image_crop: torch.Tensor, is_user_crop: bool = False):
        probs_safe = crnn_probs.clamp(1e-10, 1.0)
        entropy = -torch.sum(probs_safe * torch.log(probs_safe), dim=-1).item()
        
        crnn_conf, crnn_idx = torch.max(crnn_probs, dim=-1)
        crnn_char = self.encoder.idx_to_char.get(crnn_idx.item(), '')

        if entropy < self.threshold and not is_user_crop:
            return {
                'final_char': crnn_char,
                'confidence': crnn_conf.item(),
                'entropy': entropy,
                'routed_to_capsnet': False,
                'status': 'Fast-Track (CRNN)'
            }

        tta_views = [image_crop] 
        if is_user_crop:
            for _ in range(3):
                tta_views.append(self.user_crop_tta(image_crop))

        all_capsules = []
        all_certainties = []
        
        self.capsnet.eval()
        with torch.no_grad():
            for view in tta_views:
                view = view.to(self.device)
                outputs = self.capsnet(view.unsqueeze(0) if view.dim() == 3 else view, force_dropout=True)
                all_capsules.append(outputs["capsules"])
                all_certainties.append(outputs["certainty"])

        avg_capsules = torch.stack(all_capsules).mean(dim=0)
        avg_norms = torch.sqrt((avg_capsules ** 2).sum(dim=-1) + 1e-9).squeeze(0)
        
        capsnet_probs = torch.softmax(avg_norms, dim=-1)
        capsnet_conf, capsnet_idx = torch.max(capsnet_probs, dim=-1)
        capsnet_char = self.encoder.idx_to_char.get(capsnet_idx.item(), '')
        avg_certainty = torch.stack(all_certainties).mean().item()

        return {
            'final_char': capsnet_char,
            'confidence': capsnet_conf.item(),
            'entropy': entropy,
            'routed_to_capsnet': True,
            'capsnet_certainty': avg_certainty,
            'status': 'Expert-Routing (CapsNet + TTA)' if is_user_crop else 'Expert-Routing (CapsNet)'
        }


class CognitiveMorphologyAgent:
    """ Agent Kognitywnej Morfologii. Analizuje proporcje wycinków, tnie ligatury przez VPP oraz dynamicznie
        skaluje siłę szumu/TTA na podstawie entropii. """
    def __init__(self, capsnet_model, encoder, device='cuda'):
        self.capsnet = capsnet_model
        self.encoder = encoder
        self.device = device
        
        self.mild_tta = v2.Compose([v2.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.98, 1.02), fill=1.0)])
        self.moderate_tta = v2.Compose([v2.RandomAffine(degrees=6, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=1.0), v2.RandomApply([v2.ElasticTransform(alpha=10.0, sigma=2.0)], p=0.5)])
        self.aggressive_tta = v2.Compose([v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), fill=1.0), v2.RandomApply([v2.ElasticTransform(alpha=20.0, sigma=3.0)], p=0.8)])

    def _adaptive_segmentation(self, image_tensor: torch.Tensor):
        _, _, h, w = image_tensor.shape
        aspect_ratio = w / float(max(h, 1))
        
        if aspect_ratio > 1.35:
            vpp = torch.sum(image_tensor.squeeze(), dim=0)
            start_search = int(w * 0.3)
            end_search = int(w * 0.7)
            middle_vpp = vpp[start_search:end_search]
            cut_idx = start_search + torch.argmin(middle_vpp).item()
            
            crop_left = image_tensor[:, :, :, :cut_idx]
            crop_right = image_tensor[:, :, :, cut_idx:]
            return True, [crop_left, crop_right]
            
        return False, [image_tensor]

    def _generate_dynamic_tta(self, image_crop: torch.Tensor, entropy: float):
        tta_views = [image_crop]
        if entropy > 1.5:
            augmenter, num_samples = self.aggressive_tta, 4
        elif entropy > 0.8:
            augmenter, num_samples = self.moderate_tta, 3
        else:
            augmenter, num_samples = self.mild_tta, 2
            
        for _ in range(num_samples):
            tta_views.append(augmenter(image_crop))
        return tta_views

    def process_user_crop(self, image_crop: torch.Tensor, crnn_entropy: float):
        self.capsnet.eval()
        results = []
        was_split, sub_crops = self._adaptive_segmentation(image_crop)
        
        for crop in sub_crops:
            crop = func.interpolate(crop, size=(64, 64), mode='bilinear', align_corners=False)
            tta_views = self._generate_dynamic_tta(crop, crnn_entropy)
            
            all_capsules = []
            with torch.no_grad():
                for view in tta_views:
                    view = view.to(self.device)
                    outputs = self.capsnet(view, force_dropout=True)
                    all_capsules.append(outputs["capsules"])
            
            avg_capsules = torch.stack(all_capsules).mean(dim=0)
            avg_norms = torch.sqrt((avg_capsules ** 2).sum(dim=-1) + 1e-9).squeeze(0)
            
            conf, idx = torch.max(torch.softmax(avg_norms, dim=-1), dim=-1)
            char = self.encoder.idx_to_char.get(idx.item(), '')
            results.append((char, conf.item()))
            
        final_string = "".join([r[0] for r in results])
        avg_confidence = sum([r[1] for r in results]) / len(results)
        
        return {
            'final_text': final_string,
            'confidence': avg_confidence,
            'agent_action': 'Segmented & Dynamic TTA' if was_split else 'Dynamic TTA',
            'sub_crops_count': len(sub_crops)
        }


class CascadeRefinementNetwork:
    """ Klasa implementująca sieć kaskadową do poprawy słów wykrytych przez modele. """
    def __init__(self, capsnet_predictor, char_list, encoder_obj, matrix_dir=None, matrix_path=None):
        self.selector = DubiousRegionSelector(char_list, matrix_dir)
        self.capsnet = capsnet_predictor
        self.device = next(capsnet_predictor.parameters()).device
        self.encoder = encoder_obj
        self.char_list = char_list
        self.lc_token = "~"
        self.lc_idx = self.encoder.char_to_idx.get(self.lc_token, len(char_list))
        self.capsnet_mapping = self._get_polish_80_mapping()
        self.allowed_chars = set(self.capsnet_mapping.values())
        self.matrix_path = matrix_path

        # Wpięcie wcześniej utworzonych agentów kaskadowych
        self.gating_agent = UncertaintyGatingAgent(self.capsnet, self.encoder, entropy_threshold=0.59, device=self.device)
        self.morphology_agent = CognitiveMorphologyAgent(self.capsnet, self.encoder, device=self.device)

    @staticmethod
    def _get_polish_80_mapping():
        """ Buduje mapowanie dynamicznie na podstawie pełnej listy znaków HTR.
            Zwraca słownik łączący indeksy wyjściowe modeli ze znakami. """
        char_list = [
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
        
        # Indeksy w słowniku zaczynają się od 0
        mapping = {i: char for i, char in enumerate(char_list)}
        return mapping

    @staticmethod
    def _preprocess_crop_gpu(crop_tensor):
        crop_resized = func.interpolate(crop_tensor, size=(64, 64), mode='bilinear', align_corners=False)
        crop_norm = (crop_resized * 0.5) + 0.5
        crop_norm = torch.clamp((crop_norm - 0.2) / 0.6, 0, 1)
        mean, std = 0.1307, 0.3081
        return (crop_norm - mean) / std

    def refine_logits(self, crnn_probs, image_tensor, crnn_text=None, context_map=None, force_intensive=False, return_heatmap=False):
        # Wstępne dekodowanie CRNN do podglądu i audytu
        probs_cpu = torch.softmax(crnn_probs, dim=-1)
        top_p, top_idx = torch.max(probs_cpu, dim=-1)
        crnn_decoded_chars = [self.encoder.idx_to_char.get(idx.item(), '') for idx in top_idx]

        # Wybór niepewnych grup znaków na bazie CRNN / MC Dropout
        groups, mc_mean_probs = self.selector.select_crop_groups(
            crnn_probs,
            image_tensor,
            model_ref=self.encoder.model,
            intensive=force_intensive
        )

        heatmap_data = None
        audit_trail = []
        # Liczniki wpływu CapsNet dla metryk i podglądu w UI
        caps_routed_count = 0
        caps_changed_count = 0
        caps_forced_lc_count = 0

        # Brak niepewnych grup — pomijamy CapsNet
        if not groups:
            default_str = "".join(crnn_decoded_chars)
            audit_trail.append({
                "crnn result:": f"CRNN: {default_str}",
                "crnn+capsnet result:": "CapsNet: Skipped (routed_to_capsnet=False)",
                "final result:": f"Final: {default_str}",
                "routed_to_capsnet": False,
                "uncertainty_source": "none",
                "changed_by_capsnet": False,
                "forced_lc": False,
            })
            stats = {
                "routed_to_capsnet": False,
                "caps_routed_count": 0,
                "caps_changed_count": 0,
                "caps_forced_lc_count": 0,
            }
            return (crnn_probs, heatmap_data, audit_trail, stats) if return_heatmap else crnn_probs

        img_width = image_tensor.shape[3]
        # Przechowujemy też surowe wycinki, aby przekazać właściwy crop do gating_agent
        batch_tensors, batch_contexts, batch_metadata, batch_raw_crops = [], [], [], []
        offsets = [-4, 0, 4]

        for g_idx, g in enumerate(groups):
            best_t_idx = -1
            min_margin = float('inf')
            max_uncertainty = -1.0
            best_gap = -1

            # Wybieramy najbardziej niepewny krok czasowy w grupie
            for cand in g:
                t = cand['timestep']
                u_val = cand.get('uncertainty_val', 0.0)

                vals, _ = torch.topk(crnn_probs[t], k=2)
                margin = (vals[0] - vals[1]).item()

                if u_val > max_uncertainty + 0.001:
                    max_uncertainty, min_margin, best_t_idx, best_gap = u_val, margin, t, cand.get('closest_gap', -1)
                elif abs(u_val - max_uncertainty) < 0.001 and margin < min_margin:
                    min_margin, best_t_idx, best_gap = margin, t, cand.get('closest_gap', -1)

            if best_t_idx == -1:
                continue

            _, top_idxs = torch.topk(crnn_probs[best_t_idx], k=1)
            crnn_char = self.encoder.idx_to_char.get(top_idxs[0].item(), '')
            if crnn_char not in self.allowed_chars:
                continue

            sub_probs = probs_cpu[best_t_idx].detach().cpu().numpy()
            max_conf = float(np.max(sub_probs))
            entropy = float(-np.sum(sub_probs * np.log(sub_probs + 1e-10)))

            base_x1, base_x2 = min(c['x1'] for c in g), max(c['x2'] for c in g)
            curr_w = (base_x2 - base_x1)
            h_c, w_c = image_tensor.shape[-2], curr_w
            aspect_ratio = w_c / float(h_c + 1e-5)
            is_shapely_deformed = aspect_ratio > 1.5 or aspect_ratio < 0.35

            # Rozdzielamy niepewność z MC Dropout CRNN od niskiej pewności / geometrii CRNN
            crnn_low_conf = max_conf < 0.82 or entropy > 0.45 or is_shapely_deformed
            crnn_mc_uncertain = max_uncertainty > 0.005
            needs_capsnet = crnn_low_conf or crnn_mc_uncertain

            uncertainty_source = (
                "crnn_mc_dropout_and_low_conf" if (crnn_mc_uncertain and crnn_low_conf)
                else ("crnn_mc_dropout" if crnn_mc_uncertain
                else ("crnn_low_conf_or_geometry" if crnn_low_conf else "none"))
            )

            crnn_result_str = f"CRNN: '{crnn_char}' (conf: {max_conf:.2f})"
            if not needs_capsnet:
                # CRNN wystarczająco pewny — pomijamy CapsNet dla tej grupy
                audit_trail.append({
                    "char_index": best_t_idx,
                    "crnn result:": crnn_result_str,
                    "crnn+capsnet result:": "CapsNet: Skipped (High Confidence)",
                    "final result:": f"Final: '{crnn_char}'",
                    "routed_to_capsnet": False,
                    "uncertainty_source": uncertainty_source,
                    "changed_by_capsnet": False,
                    "forced_lc": False,
                })
                continue

            current_context_vec = None
            if context_map is not None:
                safe_t = min(max(0, best_t_idx), context_map.size(0) - 1)
                current_context_vec = context_map[safe_t]

            # Generujemy warianty przesunięć w poziomie wokół wybranej grupy
            for offset in offsets:
                curr_x1, curr_x2 = max(0, base_x1 + offset), min(img_width, base_x2 + offset)
                if curr_x2 - curr_x1 < 4:
                    continue
                crop = image_tensor[:, :, :, curr_x1:curr_x2]
                processed_crop = self._preprocess_crop_gpu(crop)

                batch_tensors.append(processed_crop)
                batch_raw_crops.append(crop)
                batch_contexts.append(
                    current_context_vec if current_context_vec is not None else torch.zeros(1024).to(self.device)
                )
                batch_metadata.append({
                    'group_idx': g_idx,
                    'timestep': best_t_idx,
                    'uncertainty_val': max_uncertainty,
                    'uncertainty_source': uncertainty_source,
                    'center_x': best_gap,
                    'x1': curr_x1,
                    'x2': curr_x2
                })

        # Brak poprawnych wycinków po filtracji szerokości
        if not batch_tensors:
            stats = {
                "routed_to_capsnet": False,
                "caps_routed_count": 0,
                "caps_changed_count": 0,
                "caps_forced_lc_count": 0,
            }
            return (crnn_probs, heatmap_data, audit_trail, stats) if return_heatmap else crnn_probs

        full_batch = torch.cat(batch_tensors, dim=0)
        full_contexts = torch.stack(batch_contexts)

        # Opinia i maska niepewności CRNN przekazywana do CapsNet
        crnn_opinions = []
        for meta in batch_metadata:
            t = meta['timestep']
            if mc_mean_probs is not None:
                crnn_opinions.append(mc_mean_probs[t])
            else:
                crnn_opinions.append(torch.exp(crnn_probs[t]))
        full_opinions = torch.stack(crnn_opinions)

        crnn_max_probs = []
        for meta in batch_metadata:
            t = meta['timestep']
            if mc_mean_probs is not None:
                p_max = torch.max(mc_mean_probs[t]).item()
            else:
                p_max = torch.max(torch.softmax(crnn_probs[t], dim=-1)).item()

            normalized_u = min(1.0, meta['uncertainty_val'] / 0.01)
            crnn_max_probs.append(max(1.0 - p_max, normalized_u))

        confidence_mask = torch.tensor(crnn_max_probs).to(self.device)

        # Relatywne granice znaku wewnątrz wycinka
        batch_boundaries = []
        for meta in batch_metadata:
            cx, x1, x2 = meta['center_x'], meta['x1'], meta['x2']
            if cx == -1:
                batch_boundaries.append(torch.tensor([0.0, 0.0, 1.0]))
            else:
                char_half_width = 10
                crop_w = x2 - x1
                rel_s = max(0.0, (cx - x1 - char_half_width) / (crop_w + 1e-6))
                rel_e = min(1.0, (cx - x1 + char_half_width) / (crop_w + 1e-6))
                batch_boundaries.append(torch.tensor([0.0, rel_s, rel_e]))

        full_boundaries = torch.stack(batch_boundaries).to(self.device)

        # Inferencja CapsNet dla przygotowanego wsadu
        self.capsnet.eval()
        with torch.no_grad():
            caps_output = self.capsnet(
                full_batch,
                word_context=full_contexts,
                confidence=confidence_mask,
                crnn_probs=full_opinions,
                boundaries=full_boundaries
            )
            caps_probs = caps_output[0] if isinstance(caps_output, tuple) else caps_output["norms"]
            if return_heatmap and isinstance(caps_output, dict) and "heatmap" in caps_output:
                heatmap_data = caps_output["heatmap"]

            batch_confs, batch_preds = torch.max(caps_probs, dim=1)

        # Wybieramy najlepszą predykcję CapsNet dla każdej grupy
        results_by_group = {}
        for i, meta in enumerate(batch_metadata):
            conf, pred_idx, g_idx = batch_confs[i].item(), batch_preds[i].item(), meta['group_idx']
            if g_idx not in results_by_group or conf > results_by_group[g_idx][0]:
                results_by_group[g_idx] = (conf, self.capsnet_mapping.get(pred_idx, '?'), meta, batch_raw_crops[i])

        for g_idx, (best_caps_conf, best_caps_char, meta, group_crop) in results_by_group.items():
            t_idx = meta['timestep']
            sub_probs = probs_cpu[t_idx].detach().cpu().numpy()
            sub_crnn_char = self.encoder.idx_to_char.get(np.argmax(sub_probs), '')
            crnn_result_str = f"CRNN: '{sub_crnn_char}'"

            crnn_step_probs = torch.exp(crnn_probs[t_idx])
            # Przekazujemy wycinek odpowiadający danej grupie zamiast full_batch[0]
            gating_decision = self.gating_agent.route_and_predict(crnn_step_probs, group_crop, is_user_crop=True)
            routed_to_capsnet = bool(gating_decision.get('routed_to_capsnet', False))
            if routed_to_capsnet:
                caps_routed_count += 1

            final_char = gating_decision['final_char'] if routed_to_capsnet else best_caps_char
            final_conf = float(gating_decision.get('confidence', best_caps_conf))
            caps_certainty = float(gating_decision.get('capsnet_certainty', best_caps_conf))
            # Wykrywamy rozjazd CapsNet względem CRNN oraz niską pewność CapsNet
            caps_conflict = routed_to_capsnet and (final_char != sub_crnn_char)
            caps_low_cert = routed_to_capsnet and (caps_certainty < 0.65 or final_conf < 0.65)

            base_source = meta.get('uncertainty_source', 'crnn_low_conf_or_geometry')
            if caps_conflict and caps_low_cert:
                uncertainty_source = f"{base_source}+capsnet_low_certainty_and_conflict"
            elif caps_conflict:
                uncertainty_source = f"{base_source}+capsnet_conflict_with_crnn"
            elif caps_low_cert:
                uncertainty_source = f"{base_source}+capsnet_low_certainty"
            else:
                uncertainty_source = base_source

            capsnet_result_str = f"CapsNet+TTA: '{final_char}' (cert: {final_conf:.2f}, routed={routed_to_capsnet})"

            changed_by_capsnet = False
            forced_lc = False

            # Aktualizacja logitów CRNN na podstawie pewności CapsNet
            if final_conf < 0.65:
                crnn_probs[t_idx, :] = 0.0
                if hasattr(self, 'lc_idx'):
                    crnn_probs[t_idx, self.lc_idx] = 10.0
                final_char = "~"
                forced_lc = True
                caps_forced_lc_count += 1
                if sub_crnn_char != "~":
                    changed_by_capsnet = True
                    caps_changed_count += 1
            elif final_conf > 0.85:
                target_idx = self.encoder.char_to_idx.get(final_char)
                if target_idx:
                    crnn_probs[t_idx, :] *= 0.1
                    crnn_probs[t_idx, target_idx] = 20.0
                if final_char != sub_crnn_char:
                    changed_by_capsnet = True
                    caps_changed_count += 1
            else:
                final_char = sub_crnn_char

            # Zapis wpisu audytowego dla podglądu w UI
            audit_trail.append({
                "char_index": t_idx,
                "crnn result:": crnn_result_str,
                "crnn+capsnet result:": capsnet_result_str,
                "final result:": f"Final: '{final_char}'",
                "routed_to_capsnet": routed_to_capsnet,
                "uncertainty_source": uncertainty_source,
                "changed_by_capsnet": changed_by_capsnet,
                "forced_lc": forced_lc,
            })

        stats = {
            "routed_to_capsnet": caps_routed_count > 0,
            "caps_routed_count": caps_routed_count,
            "caps_changed_count": caps_changed_count,
            "caps_forced_lc_count": caps_forced_lc_count,
        }
        return (crnn_probs, heatmap_data, audit_trail, stats) if return_heatmap else crnn_probs
    
    def get_global_features(self):
        """ Zwraca zagregowany wektor cech wizualnych z CapsNetu dla ostatniego batcha. """
        # Zakładamy, że CapsNet zwraca cechy przed klasyfikacją (np. z warstwy ukrytej)
        if hasattr(self, 'last_features'):
            return self.last_features
        return torch.zeros(1, 1024).to(self.device)

class SessionMemory:
    """ Pamięć epizodyczna przechowująca zweryfikowane słowa w bieżącej sesji. """
    def __init__(self, similarity_threshold=0.75):
        self.verified_words = Counter()
        self.similarity_threshold = similarity_threshold

    def update(self, word):
        if len(word) > 2:  # Ignorujemy spójniki i krótkie słowa
            self.verified_words[word] += 1

    def get_closest_match(self, dubious_text):
        if not self.verified_words:
            return None

        # Szukamy najlepiej dopasowanego słowa z historii sesji
        words = list(self.verified_words.keys())
        matches = difflib.get_close_matches(dubious_text, words, n=1, cutoff=self.similarity_threshold)

        return matches[0] if matches else None

class PersistentAuthorMemory:
    """ Trwała baza wiedzy o charakterze pisma konkretnego autora. """
    def __init__(self, author_id="default_user"):
        self.author_id = author_id
        self.db_path = f"knowledge_base_{author_id}.json"
        self.word_map = {}
        self.load_from_disk()

    def load_from_disk(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    self.word_map = json.load(f)
                tqdm.write(f'Załadowano {len(self.word_map)} trwałych poprawek dla: {self.author_id}')
            except Exception as e:
                tqdm.write(f'Błąd ładowania bazy: {e}')

    def update(self, noisy_word, corrected_word):
        # Usuwamy tagi przed zapisem, aby klucze były czyste
        clean_noisy = re.sub(r'<.*?>|~', '', str(noisy_word)).strip()
        if clean_noisy and clean_noisy != corrected_word:
            self.word_map[clean_noisy] = corrected_word
            self.save_to_disk()

    def save_to_disk(self):
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.word_map, f, ensure_ascii=False, indent=4)

    def get_match(self, noisy_text) -> Optional[str]:
        """ Zwraca poprawione słowo z bazy lub None. """
        if not noisy_text: return None
        # Czyścimy tagi przed sprawdzeniem klucza
        clean_text = re.sub(r'<.*?>|~', '', str(noisy_text)).strip()
        return self.word_map.get(clean_text, None)


class LineToWordSegmentor:
    @staticmethod
    def deslant_img(img):
        if img is None or np.sum(img) == 0: return img
        _, b = cv.threshold(img, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
        m = cv.moments(b)
        if m['mu02'] != 0:
            skew = m['mu11'] / m['mu02']
            M = np.float32([[1, skew, -0.5 * img.shape[0] * skew], [0, 1, 0]])
            img = cv.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR, borderValue=255)
        return img

    def extract_atomic_crops(self, img):
        if img is None: return []

        img_clean = self.deslant_img(img)
        thresh = threshold_sauvola(img_clean, window_size=51)
        img_arr = np.asarray(img_clean)
        binary = np.where(img_arr > float(thresh), 255, 0).astype(np.uint8)

        # Szukanie liter
        cnts, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            x, y, w, h = cv.boundingRect(c)
            if w * h > 15: boxes.append((x, y, w, h))

        if not boxes: return []
        boxes.sort(key=lambda b: b[0])

        # Analiza odstępów
        merged_boxes = []
        if len(boxes) > 0:
            current_group = [boxes[0]]
            median_height = np.median([b[3] for b in boxes])
            SPACE_THRESHOLD = median_height * 0.55  # Dynamiczny próg spacji

            for i in range(1, len(boxes)):
                prev = boxes[i - 1]
                curr = boxes[i]
                gap = curr[0] - (prev[0] + prev[2])

                if gap < SPACE_THRESHOLD:
                    current_group.append(curr)
                else:
                    merged_boxes.append(self._merge_group(current_group))
                    current_group = [curr]
            merged_boxes.append(self._merge_group(current_group))

        # Wycinanie
        results = []
        h_orig, w_orig = img.shape
        for (mx, my, mw, mh) in merged_boxes:
            pad = 4
            y1 = max(0, my - pad)
            y2 = min(h_orig, my + mh + pad)
            x1 = max(0, mx - pad)
            x2 = min(w_orig, mx + mw + pad)
            crop = img[y1:y2, x1:x2]
            if crop.shape[1] < 5 or crop.shape[0] < 5: continue
            results.append((crop, (x1, y1, x2 - x1, y2 - y1)))
        return results

    @staticmethod
    def _merge_group(group):
        if not group: return 0, 0, 0, 0
        min_x = min([b[0] for b in group])
        min_y = min([b[1] for b in group])
        max_x = max([b[0] + b[2] for b in group])
        max_y = max([b[1] + b[3] for b in group])
        return min_x, min_y, max_x - min_x, max_y - min_y

    @staticmethod
    def merge_crops(crop1, crop2, padding=2):
        """ Skleja sąsiadujące ze sobą znaki w jeden obraz dla CapsNetu. """
        # Ujednolicamy wysokość
        h1, w1 = crop1.shape[:2]
        h2, w2 = crop2.shape[:2]

        max_h = max(h1, h2)

        # Skalowanie lub padding pionowy, aby obrazki miały tę samą wysokość
        def pad_to_height(img, target_h):
            h, w = img.shape[:2]
            if h == target_h: return img
            top = (target_h - h) // 2
            bottom = target_h - h - top
            return cv.copyMakeBorder(img, top, bottom, 0, 0, cv.BORDER_CONSTANT, value=0)

        c1_padded = pad_to_height(crop1, max_h)
        c2_padded = pad_to_height(crop2, max_h)

        # Dodajemy mały odstęp między znakami
        spacer = np.zeros((max_h, padding), dtype=crop1.dtype)

        # Połączenie poziome
        merged = np.hstack([c1_padded, spacer, c2_padded])
        return merged


class PageToLineSegmentor:
    """ Algorytm Śledzenia Linii:
        Tradycyjna segmentacja oparta na prostokątnych ramkach zawodzi w przypadku gęstego pisma odręcznego,
        gdzie wydłużenia dolne nachodzą na przestrzeń zajmowaną przez wiersz poniżej. Algorytm Line Follower
        rozwiązuje ten problem, traktując separator linii jako optymalną ścieżkę (seam) w grafie wagowym.
        Proces składa się z czterech kluczowych etapów:
        1. Konstrukcja Mapy Kosztów (Cost Map): Piksele białe otrzymująkoszt 1, czarne 255.
        2. Inicjalizacja: Wyznaczanie przybliżonych środków przerw na podstawie rzutu poziomego.
        3. Optymalizacja Ścieżki: Algorytm przesuwa się od lewej do prawej,
           wybierając piksele o najniższym skumulowanym koszcie (omijanie "gór" atramentu).
        4. Rektyfikacja: Mapowanie pofalowanego obszaru na prostokątny obraz wejściowy dla sieci CRNN. """
    def __init__(self, min_line_height=15):
        self.min_line_height = min_line_height

    def extract_lines(self, img):
        """ Optymalizacja Seam Carving poprzez downscaling. """
        if img is None: return []

        # Zabezpieczenie przed zbyt małym obrazem
        h, w = img.shape
        if h < 50 or w < 50:
            return [img]

        scale_factor = 512.0 / w if w > 512 else 1.0

        if scale_factor < 1.0:
            small_img = cv.resize(img, (0, 0), fx=scale_factor, fy=scale_factor)
        else:
            small_img = img

        # Progowanie
        binary_small = cv.adaptiveThreshold(small_img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2)

        # Znajdowanie przerw
        proj = np.sum(binary_small, axis=1)
        gap_indices_small = self._find_line_gaps(proj, small_img.shape[0])
        if not gap_indices_small:
            return [img]

        # Szukanie ścieżek
        seams_small = []
        for y_start in gap_indices_small:
            path = self._find_optimal_seam(binary_small, y_start)
            seams_small.append(path)

        seams_full = [np.zeros(w, dtype=int)]

        for s_small in seams_small:
            # Przygotowanie danych
            s_reshaped = s_small.astype(np.float32).reshape(1, -1)
            resized_seam = cv.resize(s_reshaped, (w, 1), interpolation=cv.INTER_LINEAR)

            # Jawne wymuszenie ndarray przed użyciem .flatten()
            s_full_array = np.asarray(resized_seam)
            s_full_flat = s_full_array.flatten()

            # Skalowanie wartości w osi Y (powrót do oryginalnej wysokości)
            s_full = (s_full_flat / scale_factor).astype(int)
            seams_full.append(np.clip(s_full, 0, h - 1))

        # Dolna krawędź
        seams_full.append(np.full(w, h - 1, dtype=int))

        # Wycinanie linii
        lines = []
        for i in range(len(seams_full) - 1):
            top_seam = seams_full[i]
            bottom_seam = seams_full[i + 1]

            line_crop = self._extract_by_seams(img, top_seam, bottom_seam)

            if line_crop.shape[0] > self.min_line_height:
                lines.append(line_crop)

        return lines

    @staticmethod
    def _find_line_gaps(projection, height):
        """ Znajduje indeksy Y będące w środku białych przerw między liniami. """
        smoothed = np.convolve(projection, np.ones(5) / 5, mode='same')
        threshold = float(np.mean(smoothed)) * 0.2

        gaps = np.where(smoothed < threshold)[0]
        if len(gaps) == 0: return []

        centers = []
        if len(gaps) > 0:
            start = gaps[0]
            for i in range(1, len(gaps)):
                if gaps[i] - gaps[i - 1] > 10:
                    centers.append((start + gaps[i - 1]) // 2)
                    start = gaps[i]
            centers.append((start + gaps[-1]) // 2)
        return centers

    @staticmethod
    def _find_optimal_seam(binary, y_start):
        """ Algorytm szukania ścieżki o najmniejszym koszcie (najmniej atramentu). Wykorzystuje uproszczone programowanie dynamiczne. """
        h, w = binary.shape
        cost_map = np.where(binary > 0, 255, 1).astype(np.float32)

        path = np.zeros(w, dtype=int)
        current_y = y_start
        path[0] = current_y

        for x in range(1, w):
            # Definiujemy potencjalne ruchy (góra, prosto, dół)
            candidates = np.array([current_y - 1, current_y, current_y + 1])

            # Zabezpieczamy przed wyjściem poza obraz
            y_range = np.clip(candidates, 0, h - 1)

            # Pobieramy koszty dla tych 3 pikseli w aktualnej kolumnie x
            costs = cost_map[y_range, x]
            min_idx = np.argmin(costs)
            current_y = y_range[min_idx]
            path[x] = current_y

        return path

    @staticmethod
    def _extract_by_seams(img, top_seam, bottom_seam):
        """ Mapuje pofalowaną linię na prostokąt. """
        h_orig, w_orig = img.shape

        # Wyznaczanie docelowej wysokości na podstawie średniej różnicy między górnym a dolnym seamem
        target_h = max(1, int(np.mean(bottom_seam - top_seam)))
        line_img = np.full((target_h, w_orig), 255, dtype=np.uint8)

        for x in range(w_orig):
            # Próbkowanie pionowe wzdłuż krzywizny seamu, tak aby zachować proporcje i uniknąć zniekształceń
            raw_linspace = np.linspace(top_seam[x], bottom_seam[x], target_h)
            y_indices = np.clip(np.round(raw_linspace).astype(int), 0, h_orig - 1)

            # Kopiowanie pikseli z oryginalnego obrazu do nowego prostokątnego obrazu, żeby zachować integralność linii
            line_img[:, x] = img[y_indices, x]
        return line_img


class CRNNInferencePipeline:
    """ Główny koordynator procesu inferencji HTR. Klasa zarządza pełnym potokiem przetwarzania: od surowego skanu strony,
        przez segmentację i wieloetapowe rozpoznawanie, aż po interaktywną korektę. """
    def __init__(self, crnn_model, char_list, device, transformer_path=None, verbose=True, caps_weights_path=None, al_manager=None):
        # Parametry sprzętowe i modele
        self.device = device
        self.use_fp16 = False
        self.model = crnn_model.to(device)
        self.model.eval()

        # Moduły przetwarzania
        self.preprocessor = ImagePreprocessor
        self.line_segmentor = PageToLineSegmentor()
        self.segmentor = LineToWordSegmentor()
        self.geo_corrector = GeometryCorrector()

        # Indeks 0 to na sztywno [blank]
        clean_chars = [c for c in char_list if c != '[blank]']
        self.chars = clean_chars
        self.char_list = ['[blank]'] + clean_chars
        self.idx_to_char = {i: c for i, c in enumerate(self.char_list)}
        self.char_to_idx = {v: k for k, v in self.idx_to_char.items()}

        # Modele dodatkowe (CapsNet + Transformer) z uwzględnieniem profili Active Learning
        user_paths = al_manager.get_model_paths(use_onnx=False) if al_manager is not None else {}
        resolved_caps_path = caps_weights_path or user_paths.get("caps") or CAPS_WEIGHTS
        resolved_trans_path = transformer_path or user_paths.get("trans")

        # Inicjalizacja CapsNetu
        self.capsnet = CapsNet(num_classes=len(self.char_list)).to(device)
        if resolved_caps_path and os.path.exists(resolved_caps_path):
            try:
                caps_ckpt = torch.load(resolved_caps_path, map_location=device)
                caps_state = caps_ckpt.get("model_state", caps_ckpt) if isinstance(caps_ckpt, dict) else caps_ckpt
                self.capsnet.load_state_dict(caps_state, strict=False)
            except Exception as e:
                if verbose:
                    tqdm.write(f"[{now()}] Ostrzeżenie podczas ładowania wag CapsNet: {e}")
        self.capsnet.eval()

        self.transformer: Optional[TransformerRefiner] = (
            TransformerRefiner(resolved_trans_path, device) if resolved_trans_path else None
        )

        # Powiązanie kaskady poprawek CapsNet
        self.refiner = CascadeRefinementNetwork(
            capsnet_predictor=self.capsnet,
            char_list=self.char_list,
            encoder_obj=self,
            matrix_dir=MATRIX_DIR,
            matrix_path=MATRIX_FILE
        )

        # Inicjalizacja tunera i augmentora dla uczenia aktywnego
        self.projector = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 768)
        ).to(device)
        trans_module = getattr(self.transformer, "model", None) if self.transformer is not None else None
        trans_tokenizer = getattr(self.transformer, "tokenizer", None) if self.transformer is not None else None
        self.tuner = JointFeedbackFineTuner(
            crnn_model=self.model,
            caps_model=self.capsnet,
            transformer_model=trans_module,
            encoder=self,
            device=self.device,
            tokenizer=trans_tokenizer,
            language="pl"
        )
        self.augmentor = FeedbackAugmentor()

        # Inicjalizacja pamięci sesyjnej i trwałej
        self.ort_session = None
        if al_manager is not None:
            self.onnx_path = al_manager.get_model_paths(use_onnx=True).get("crnn", str(CRNN_WEIGHTS).replace(".pth", "_int8.onnx"))
        else:
            self.onnx_path = str(CRNN_WEIGHTS).replace(".pth", "_int8.onnx")
        self.load_onnx_if_exists()

    def _prepare_batch(self, crops):
        """ Przygotowuje wspólny tensor dla wszystkich słów ze strony z paddingiem. """
        processed_tensors = []
        for crop in crops:
            h_c, w_c = crop.shape
            new_w = int(w_c * (64 / h_c)) if h_c > 0 else 64
            img_resized = cv.resize(crop, (max(new_w, 10), 64))
            img_t = torch.from_numpy(img_resized).float()
            img_t = (img_t / 255.0 - 0.5) / 0.5
            processed_tensors.append(img_t)

        max_w = max(t.size(-1) for t in processed_tensors)

        # Neutralne tło po normalizacji
        padded_tensors = [
            func.pad(t, (0, max_w - t.size(-1)), mode='constant', value=-1.0)
            for t in processed_tensors
        ]

        return torch.stack(padded_tensors).unsqueeze(1).to(self.device)

    def _cleanup_memory(self):
        """ Jawne zwalnianie nieużywanych zasobów GPU i RAM. """
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()

    def _prefetch_worker(self, file_list, queue_obj):
        """ Metoda pracująca w tle z obsługą błędów odczytu plików. """
        for full_path in file_list:
            try:
                raw_img = cv.imread(full_path, cv.IMREAD_GRAYSCALE)
                if raw_img is None:
                    tqdm.write(f'Błąd: Nie można wczytać {full_path}')
                    continue

                prepro = cast(ImagePreprocessor, cast(Any, self.preprocessor))
                processed_page = prepro.full_pipeline(raw_img)

                lines_img_data = self.line_segmentor.extract_lines(processed_page)

                queue_obj.put({
                    'path': full_path,
                    'processed_page': processed_page,
                    'lines_img_data': lines_img_data
                })
            except Exception as e:
                tqdm.write(f'Krytyczny błąd prefetchingu dla {full_path}: {e}')

        # Sygnał zakończenia
        queue_obj.put(None)

    @staticmethod
    def calculate_entropy(logits, T=1.4):
        """ Oblicza średnią entropię dla słowa.
            Wzór: H = -Σ p * log(p)
            T (Temperatura): skaluje logity, aby uniknąć "sztucznej pewności" modelu. """
        # Skalujemy logity przez temperaturę T przed nałożeniem Softmaxu
        probs = func.softmax(logits.float() / T, dim=-1)

        # Obliczamy entropię
        entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1)

        return entropy.mean().item()


    def predict_single_word_refinement(self, logits_or_img, single_caps_img, context_map=None, prefix_context=""):
        """ Łączy dekodowanie CTC z korekcją kaskadową CapsNet oraz ByT5 i zwraca komplet metadanych dla Workera/UI. """
        # Wyznaczamy logity CRNN i kontekst (gdy wejściem jest obraz 3D, robimy forward na CRNN)
        if logits_or_img.dim() == 3:
            img_batch = logits_or_img.unsqueeze(0).to(self.device)
            with torch.inference_mode():
                raw_logits, ctx = self.model(img_batch, return_context=True)
            crnn_logits = raw_logits[:, 0, :].clone()
            context_map = ctx[0] if ctx is not None else None
        else:
            crnn_logits = logits_or_img.clone()

        # Bazowy odczyt CTC z CRNN przed korekcją kaskadową
        _, crnn_plain, crnn_confs, _ = self._decode_ctc_with_mask(crnn_logits)
        audit_trail = []
        # Domyślne statystyki CapsNet dla pojedynczego słowa
        caps_stats = {
            "routed_to_capsnet": False,
            "caps_routed_count": 0,
            "caps_changed_count": 0,
            "caps_forced_lc_count": 0,
        }

        # Korekta logitów przez CapsNet (jeśli refiner jest podpięty)
        if self.refiner is not None:
            refined_out = self.refiner.refine_logits(
                crnn_logits,
                single_caps_img,
                crnn_text=crnn_plain,
                context_map=context_map,
                return_heatmap=True
            )
            # Rozpakowujemy statystyki CapsNet jeśli refiner je zwrócił
            if isinstance(refined_out, tuple):
                refined_logits = refined_out[0]
                audit_trail = refined_out[2] if len(refined_out) > 2 else []
                if len(refined_out) > 3 and isinstance(refined_out[3], dict):
                    caps_stats.update(refined_out[3])
            else:
                refined_logits = refined_out
        else:
            refined_logits = crnn_logits

        # Maska niepewnych kroków czasowych na bazie skorygowanych logitów
        probs = func.softmax(refined_logits, dim=-1)
        max_p, _ = torch.max(probs, dim=-1)
        timestep_mask = (max_p < LOW_CONFIDENCE_CHAR_LIMIT).cpu().numpy()

        _, caps_plain, caps_confs, _ = self._decode_ctc_with_mask(refined_logits, timestep_mask=timestep_mask)
        hybrid_conf = float(np.mean(caps_confs)) if caps_confs else (float(np.mean(crnn_confs)) if crnn_confs else 0.0)

        # Wygładzenie semantyczne i słownikowe przez Transformer
        clean_caps = caps_plain.strip()
        if self.transformer is not None and clean_caps:
            try:
                final_text = self.transformer.refine(clean_caps, prefix_context=prefix_context)
            except Exception:
                final_text = caps_plain
        else:
            final_text = caps_plain

        # Zbieramy źródła niepewności z audytu, z fallbackiem do niskiej pewności CRNN
        uncertainty_sources = [
            entry.get("uncertainty_source")
            for entry in audit_trail
            if isinstance(entry, dict) and entry.get("uncertainty_source") not in (None, "none")
        ]
        primary_uncertainty_source = uncertainty_sources[0] if uncertainty_sources else (
            "crnn_low_confidence" if any(int(m) for m in timestep_mask) else "none"
        )

        # Ujednolicamy wynik końcowy we wpisach audytu dla UI
        for entry in audit_trail:
            if isinstance(entry, dict):
                entry["final result:"] = f"Final: '{final_text}'"

        return {
            "crnn_result": crnn_plain,
            "capsnet_result": caps_plain,
            "final_result": final_text,
            "hybrid_confidence": hybrid_conf,
            "uncertainty_mask": [int(m) for m in timestep_mask],
            "routed_to_capsnet": bool(caps_stats["routed_to_capsnet"]),
            "caps_routed_count": int(caps_stats["caps_routed_count"]),
            "caps_changed_count": int(caps_stats["caps_changed_count"]),
            "caps_forced_lc_count": int(caps_stats["caps_forced_lc_count"]),
            "uncertainty_source": primary_uncertainty_source,
            "uncertainty_sources": uncertainty_sources,
            "audit_trail": audit_trail
        }

    def predict_batch(self, tensors_crnn, tensors_caps, prefix_context=""):
        """ Główna metoda dla generatora danych i Workera. Przyjmuje listy tensorów CRNN i CapsNet. """
        if not tensors_crnn:
            return []

        logits = None
        context_maps = None
        batch_size = len(tensors_crnn)

        if hasattr(self, 'ort_session') and self.ort_session is not None:
            max_w = max(t.size(-1) for t in tensors_crnn)
            padded = [func.pad(t, (0, max_w - t.size(-1)), mode='constant', value=-1.0) for t in tensors_crnn]

            batch_np = torch.stack(padded).cpu().numpy()
            if batch_np.ndim == 3:
                batch_np = np.expand_dims(batch_np, axis=1)

            ort_inputs = {self.ort_session.get_inputs()[0].name: batch_np}
            ort_outs = self.ort_session.run(None, ort_inputs)

            logits = torch.tensor(ort_outs[0]).to(self.device)
            if len(ort_outs) > 1 and ort_outs[1] is not None:
                ctx_tensor = torch.tensor(ort_outs[1]).to(self.device)
                # Ujednolicenie osi batcha: w PyTorch context_maps ma kształt [batch, time_steps, dim]
                if ctx_tensor.dim() == 3 and ctx_tensor.size(1) == batch_size and ctx_tensor.size(0) != batch_size:
                    ctx_tensor = ctx_tensor.permute(1, 0, 2).contiguous()
                context_maps = ctx_tensor
            else:
                context_maps = [None] * batch_size
        else:
            max_w = max(t.size(-1) for t in tensors_crnn)
            padded_tensors = [func.pad(t, (0, max_w - t.size(-1)), mode='constant', value=-1.0) for t in tensors_crnn]
            images_batch = torch.stack(padded_tensors).to(self.device)

            if images_batch.dim() == 3:
                images_batch = images_batch.unsqueeze(1)

            use_fp16 = getattr(self, 'use_fp16', False)
            if use_fp16:
                images_batch = images_batch.half()

            with torch.inference_mode():
                logits, context_maps = self.model(images_batch, return_context=True)

        page_metadata = []
        time_steps, actual_batch_size, _ = logits.shape
        _ = time_steps
        running_context = prefix_context

        for b in range(actual_batch_size):
            current_logits = logits[:, b, :]
            if isinstance(context_maps, list):
                current_context = context_maps[b] if b < len(context_maps) else None
            elif context_maps is not None and context_maps.dim() >= 2 and b < context_maps.size(0):
                current_context = context_maps[b]
            else:
                current_context = None

            single_caps_img = tensors_caps[b].to(self.device)
            if single_caps_img.dim() == 3:
                single_caps_img = single_caps_img.unsqueeze(0)

            meta = self.predict_single_word_refinement(
                current_logits,
                single_caps_img,
                current_context,
                prefix_context=running_context
            )
            if meta.get("final_result"):
                running_context = f"{running_context} {meta['final_result']}".strip()[-50:]
            page_metadata.append(meta)

        return page_metadata

    def predict_page_batched(self, word_crops):
        if not word_crops:
            return []

        tensors_crnn = []
        tensors_caps = []
        valid_boxes = []

        for crop, box in word_crops:
            h_c, w_c = crop.shape[:2]
            if h_c < 2 or w_c < 2:
                continue

            # Przygotowanie dla CRNN
            new_w = max(16, int(w_c * (64 / h_c)))
            img_resized = cv.resize(crop, (new_w, 64), interpolation=cv.INTER_AREA)

            t_crnn = (torch.from_numpy(img_resized).float().unsqueeze(0) / 255.0 - 0.5) / 0.5
            tensors_crnn.append(t_crnn)

            # Przygotowanie dla CapsNet
            _, img_bin = cv.threshold(img_resized, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
            caps_ready = ImagePreprocessor.standardize_ink_thickness(img_bin, target_thickness=3)

            t_caps = (torch.from_numpy(caps_ready).float().unsqueeze(0) / 255.0 - 0.5) / 0.5
            tensors_caps.append(t_caps)

            valid_boxes.append(box)

        initial_context = getattr(self, 'last_full_line_context', "") or ""
        raw_results = self.predict_batch(tensors_crnn, tensors_caps, prefix_context=initial_context)

        final_metas = []
        for i, meta in enumerate(raw_results):
            bx, by, bw, bh = valid_boxes[i]
            meta.update({
                'box': (bx, by, bw, bh),
                'uncertainty_rects': meta.get('uncertainty_mask', [])
            })
            final_metas.append(meta)

        return final_metas

    def caps_predict_helper(self, img_np, threshold=0.75):
        """ Przewidywanie jednego lub wielu znaków przez CapsNet na wspólnym wycinku. """
        if img_np is None or img_np.size == 0:
            return []

        if img_np.ndim == 3:
            img_np = cv.cvtColor(img_np, cv.COLOR_BGR2GRAY)

        # Wymuszenie jasnego atramentu na ciemnym tle (zgodne z eMNIST i zerowym płótnem)
        if np.mean(img_np) > 127:
            img_np = 255 - img_np

        self.capsnet.eval()
        with torch.no_grad():
            h, w = img_np.shape[:2]
            scale = 64.0 / max(h, w, 1)
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            resized = cv.resize(img_np, (new_w, new_h), interpolation=cv.INTER_AREA)

            # Centrowanie na 64x64
            canvas = np.zeros((64, 64), dtype=np.uint8)
            offset_y = (64 - new_h) // 2
            offset_x = (64 - new_w) // 2
            canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

            # Przygotowanie tensora zgodnie ze standaryzacją eMNIST
            img_t = torch.from_numpy(canvas).float().unsqueeze(0).unsqueeze(0).to(self.device)
            img_t = (img_t / 255.0 - 0.1307) / 0.3081

            # Forward Pass — pobieramy normy wszystkich kapsułek
            output = self.capsnet(img_t)
            norms = output["norms"] if isinstance(output, dict) else (output[0] if isinstance(output, (tuple, list)) else output)

            # Obliczamy normę dla każdej kapsułki
            v_mag = norms.reshape(-1)

            # Szukamy wszystkich kandydatów powyżej progu
            confs, indices = torch.topk(v_mag, k=min(5, v_mag.size(0)))

            detected = []
            for c, idx in zip(confs, indices):
                if c > threshold:
                    char = self.idx_to_char.get(idx.item(), '?')

                    # Ignorujemy blanki i spacje
                    if char and char not in {'[blank]', ' '}:
                        detected.append({
                            'char': char,
                            'confidence': c.item()
                        })

            return detected

    def _perform_online_learning(self, page_data, al_manager):
        """ Trwała adaptacja wag i pamięć słownikowa autora przy użyciu Hybrid Bayesian Active Learning. """
        trans_module = getattr(self.transformer, "model", None) if self.transformer is not None else None
        trans_tokenizer = getattr(self.transformer, "tokenizer", None) if self.transformer is not None else None

        if getattr(self, 'tuner', None) is None:
            from Refinement.HybridBayesianActiveLearning import JointFeedbackFineTuner, FeedbackAugmentor
            self.tuner = JointFeedbackFineTuner(
                crnn_model=self.model,
                caps_model=self.refiner.capsnet if self.refiner else self.capsnet,
                transformer_model=trans_module,
                encoder=self,
                device=self.device,
                tokenizer=trans_tokenizer,
                language="pl"
            )
            self.augmentor = FeedbackAugmentor()
        else:
            if not hasattr(self, 'augmentor'):
                from Refinement.HybridBayesianActiveLearning import FeedbackAugmentor
                self.augmentor = FeedbackAugmentor()

        learned_count = 0

        # Inicjalizacja licznika wewnątrz instancji
        if not hasattr(self, 'unsaved_learning_steps'):
            self.unsaved_learning_steps = 0

        # Pobieramy próg z zapisanego atrybutu lub domyślnie 50
        save_threshold = getattr(self, 'SAVE_THRESHOLD', 50)

        for crop_data, meta in zip(page_data['crops'], page_data['metadatas']):
            # Pobieramy wynik wizji, ostateczną korektę oraz kontekst poprzedniej linii
            noisy_vision = meta.get('capsnet_result') or meta.get('crnn_result', '')
            final_correction = meta.get('final_result')
            prev_context = meta.get('prev_context', '')

            # Sprawdzamy, czy nastąpiła korekta manualna/semantyczna
            if final_correction and noisy_vision != final_correction:

                # Utrwalamy w bazie słownikowej / pamięci sesyjnej transformera
                if self.transformer and hasattr(self.transformer, 'session_memory'):
                    self.transformer.session_memory.update(noisy_vision, final_correction)

                # Przygotowanie wsadu i generowanie augmentacji przez FeedbackAugmentor
                img_t = self._prepare_batch([crop_data[0]])
                augmented_batch = self.augmentor.generate_variations(img_t, num_variations=4)

                # Dostrajanie kaskady (CRNN + CapsNet + ByT5)
                try:
                    self.tuner.fine_tune_on_feedback(
                        images_batch=augmented_batch,
                        original_pred_text=noisy_vision,
                        corrected_text=final_correction,
                        segmentor=self.segmentor,
                        prev_context=prev_context
                    )
                    learned_count += 1
                    self.unsaved_learning_steps += 1
                except Exception as e:
                    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd podczas dostrajania wag w locie: {e}")

        # Przywrócenie trybu ewaluacji po krokach fine-tuningu przed dalszą inferencją
        self.model.eval()
        if self.capsnet is not None:
            self.capsnet.eval()
        if trans_module is not None:
            trans_module.eval()

        # Logika trwałego zapisu po osiągnięciu progu kroków
        if self.unsaved_learning_steps >= save_threshold and al_manager is not None:
            tqdm.write(f"\n[{time.strftime('%H:%M:%S')}] Osiągnięto próg adaptacji ({save_threshold}). Trwa utrwalanie wag przez ActiveLearningManager.")
            try:
                # Zapewnienie finalizacji resztek gradientów w buforze akumulacji
                if hasattr(self.tuner, 'finalize_session_learning'):
                    self.tuner.finalize_session_learning()

                tqdm.write(f"[{time.strftime('%H:%M:%S')}] AL_MANAGE: Próg osiągnięty. Synchronizacja.")

                # Zapis spersonalizowanej kaskady (.pth, wersjonowanie, ONNX INT8 i aktualizacja 'latest')
                success = al_manager.save_optimized_cascade(
                    crnn=self.model,
                    caps=self.capsnet,
                    transformer=trans_module,
                    encoder=self
                )

                if success:
                    self.unsaved_learning_steps = 0
                    self.onnx_path = al_manager.get_model_paths(use_onnx=True).get("crnn", self.onnx_path)
                    self.load_onnx_if_exists()
                    tqdm.write('SYSTEM ZAKOŃCZYŁ NAUKĘ: Wagi kaskady i modele Edge AI ONNX zostały pomyślnie zaktualizowane.')
                else:
                    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Ostrzeżenie: ActiveLearningManager zgłosił problem podczas zapisu kaskady.")

            except PermissionError as pe:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd uprawnień przy zapisie lub rotacji backupu wag: {pe}")
            except FileNotFoundError as fnf:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd ścieżki: Brak katalogu docelowego lub pliku podczas zapisu wag: {fnf}")
            except OSError as ose:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd systemu plików (np. brak miejsca na dysku lub blokada pliku): {ose}")
            except RuntimeError as rte:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd serializacji PyTorch lub eksportu grafu ONNX: {rte}")
            except (ValueError, TypeError) as ve:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd parametrów modelu lub tensorów podczas kwantyzacji: {ve}")
            except Exception as e:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Nieoczekiwany, krytyczny błąd zapisu wag: {e}")

        if learned_count > 0:
            tqdm.write(f'Skumulowano {learned_count} nowych poprawek. Łącznie do zapisu: {self.unsaved_learning_steps}/{save_threshold}')


    def export_and_quantize_to_onnx(self, output_dir: Optional[str] = None) -> dict[str, Optional[str]]:
        """ Konwertuje spersonalizowany CRNN do ONNX INT8, CapsNet do FP16 oraz ByT5/LoRA do FP16. """
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Rozpoczynam wspólną optymalizację (CRNN -> INT8, CapsNet -> FP16, ByT5 -> FP16).")

        target_dir = output_dir if output_dir else os.path.dirname(os.path.abspath(CRNN_WEIGHTS))
        os.makedirs(target_dir, exist_ok=True)

        crnn_fp32_onnx_path = os.path.join(target_dir, "WordLevelResNetCRNN_temp_fp32.onnx")
        crnn_int8_onnx_path = os.path.join(target_dir, "WordLevelResNetCRNN_int8.onnx")
        caps_fp32_onnx_path = os.path.join(target_dir, "CharLevelCapsNet_temp_fp32.onnx")
        caps_fp16_onnx_path = os.path.join(target_dir, "CharLevelCapsNet_fp16.onnx")
        caps_fp16_pth_path = os.path.join(target_dir, "CharLevelCapsNet_fp16.pth")

        exported_paths: dict[str, Optional[str]] = {
            "crnn_int8_onnx": None,
            "caps_fp16_onnx": None,
            "caps_fp16_pth": None,
            "transformer_lora_fp16": None,
        }

        self.model.eval()
        self.model.to("cpu")

        # 1. Eksport i dynamiczna kwantyzacja CRNN do ONNX INT8
        try:
            dummy_input = torch.randn(1, 1, 64, 576)
            torch.onnx.export(
                self.model,
                dummy_input,
                crnn_fp32_onnx_path,
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=["input_images"],
                output_names=["logits", "context_maps"],
                dynamic_axes={
                    "input_images": {0: "batch_size", 3: "width"},
                    "logits": {0: "time_steps", 1: "batch_size"},
                    "context_maps": {0: "time_steps", 1: "batch_size"},
                },
            )

            quantize_dynamic(
                model_input=crnn_fp32_onnx_path,
                model_output=crnn_int8_onnx_path,
                weight_type=QuantType.QUInt8,
            )
            exported_paths["crnn_int8_onnx"] = crnn_int8_onnx_path
            self.onnx_path = crnn_int8_onnx_path
            self.load_onnx_if_exists()
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] Wygenerowano CRNN INT8 ONNX: {crnn_int8_onnx_path}")
        except Exception as e:
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd podczas kwantyzacji CRNN do INT8: {e}")
        finally:
            if os.path.exists(crnn_fp32_onnx_path):
                os.remove(crnn_fp32_onnx_path)
            self.model.to(self.device)

        """ Konwersja CapsNet wyłącznie do FP16, ze względu na naturze CapsNet, który podczas routingu w INT8 byłby zbyt mało precyzyjny w określaniu
            wszystkich cech geometrycznych znaku, tracąc tym samym sens kaskadowej korekcji. Poza tym, ma być on weryfikatorem, więc INT8 całkowicie straciłby sens. """
        if self.capsnet is not None:
            self.capsnet.eval()
            self.capsnet.to("cpu")
            try:
                caps_fp16_state = {
                    k: (v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu())
                    for k, v in self.capsnet.state_dict().items()
                }
                torch.save({"model_state": caps_fp16_state, "precision": "fp16"}, caps_fp16_pth_path)
                exported_paths["caps_fp16_pth"] = caps_fp16_pth_path

                try:
                    from onnxruntime.transformers.float16 import convert_float_to_float16
                except ImportError:
                    convert_float_to_float16 = None

                if convert_float_to_float16 is not None:
                    class _CapsNetFP16ExportWrapper(nn.Module):
                        def __init__(self, caps_module):
                            super().__init__()
                            self.caps = caps_module

                        def forward(self, x, word_context, confidence, crnn_probs, boundaries):
                            out = self.caps(
                                x,
                                word_context=word_context,
                                confidence=confidence,
                                crnn_probs=crnn_probs,
                                boundaries=boundaries,
                            )
                            if isinstance(out, dict):
                                return out["norms"]
                            return out[0] if isinstance(out, tuple) else out

                    num_cls = len(self.char_list)
                    wrapper = _CapsNetFP16ExportWrapper(self.capsnet).eval()
                    torch.onnx.export(
                        wrapper,
                        (
                            torch.randn(1, 1, 64, 64),
                            torch.zeros(1, 1024),
                            torch.zeros(1),
                            torch.zeros(1, num_cls),
                            torch.tensor([[0.0, 0.0, 1.0]]),
                        ),
                        caps_fp32_onnx_path,
                        export_params=True,
                        opset_version=14,
                        do_constant_folding=True,
                        input_names=["image", "word_context", "confidence", "crnn_probs", "boundaries"],
                        output_names=["norms"],
                        dynamic_axes={
                            "image": {0: "batch_size"},
                            "word_context": {0: "batch_size"},
                            "confidence": {0: "batch_size"},
                            "crnn_probs": {0: "batch_size"},
                            "boundaries": {0: "batch_size"},
                            "norms": {0: "batch_size"},
                        },
                    )
                    fp32_proto = onnx.load(caps_fp32_onnx_path)
                    fp16_proto = convert_float_to_float16(fp32_proto, keep_io_types=True)
                    onnx.save(fp16_proto, caps_fp16_onnx_path)
                    exported_paths["caps_fp16_onnx"] = caps_fp16_onnx_path
                    self.caps_onnx_path = caps_fp16_onnx_path

                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Wygenerowano CapsNet FP16 w: {target_dir}")
            except Exception as e:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Ostrzeżenie podczas eksportu CapsNet do FP16: {e}")
            finally:
                if os.path.exists(caps_fp32_onnx_path):
                    os.remove(caps_fp32_onnx_path)
                self.capsnet.to(self.device)
                if self.device.type == "cuda":
                    self.capsnet.half()

        """ Konwersja ByT5 do FP16 na GPU oraz zapis adaptera LoRA użytkownika w FP16.
            Tutaj też tylko FP16, ponieważ Transformer operuje na poziomie pojedynczych bajtów,
            a nadmierna kwantyzacja byłaby problematyczna dla macierzy uwagi, nadmiernie propagując błędy. """
        if getattr(self, "transformer", None) is not None:
            t_model = getattr(self.transformer, "model", None)
            if t_model is not None:
                t_model.eval()
                try:
                    t_model.half()
                    if hasattr(t_model, "save_pretrained") and getattr(t_model, "peft_config", None):
                        lora_fp16_dir = os.path.join(target_dir, "byt5_lora_fp16")
                        os.makedirs(lora_fp16_dir, exist_ok=True)
                        t_model.save_pretrained(lora_fp16_dir)
                        exported_paths["transformer_lora_fp16"] = lora_fp16_dir
                        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Wygenerowano adapter ByT5 LoRA FP16: {lora_fp16_dir}")
                    else:
                        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Przełączono bazowy ByT5 na FP16 (brak adaptera LoRA do zapisu per profil).")
                except Exception as e:
                    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Ostrzeżenie podczas optymalizacji ByT5 do FP16: {e}")
                finally:
                    if self.device.type != "cuda":
                        t_model.float()
                    t_model.eval()

        return exported_paths


    @staticmethod
    def calculate_session_metrics(session_data):
        """ Analizuje całą sesję, oblicza CER, WER i zysk pewności. """
        total_words = 0
        wrong_words = 0
        all_gains = []
        references = []
        hypotheses = []

        for page in session_data:
            for meta in page['metadatas']:
                pred = meta.get('capsnet_result', '')
                gt = meta.get('final_result', '')

                if gt:
                    references.append(gt)
                    hypotheses.append(pred)

                    # WER
                    total_words += 1
                    if pred != gt:
                        wrong_words += 1

                # Zysk pewności
                all_gains.append(meta.get('confidence_gain', 0))

        cer = calculate_cer(references, hypotheses)
        wer = (wrong_words / total_words) * 100 if total_words > 0 else 0
        avg_gain = np.mean(all_gains) * 100 if all_gains else 0

        return cer, wer, avg_gain


    def _prepare_single_tensor(self, crop):
        """ Pomocnicza metoda standaryzacji obrazu słowa do 64px wysokości. """
        h, w = crop.shape[:2]
        new_w = max(16, int(w * (64 / h)))
        resized = cv.resize(crop, (new_w, 64), interpolation=cv.INTER_AREA)
        t = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0).to(self.device)
        return (t / 255.0 - 0.5) / 0.5


    def predict_automatic(self, package, prefix_context=""):
        """ Tryb wsadowy: Segmentacja wiersza na pojedyncze słowa przed inferencją.
            Zintegrowany z pełną ścieżką audytu i metrykami CapsNet dla interfejsu użytkownika. """
        current_img = package['processed_page']
        current_crops = []
        current_metas = []

        # Kroczący kontekst językowy między słowami na stronie
        current_full_context = prefix_context
        # Agregaty metryk CapsNet na poziomie całej strony
        total_routed_words = 0
        total_caps_changes = 0
        total_caps_forced_lc = 0

        for line_img in package['lines_img_data']:
            if line_img is None or line_img.size == 0:
                continue

            # Segmentacja linii na pojedyncze słowa
            word_crops_info = self.segmentor.extract_atomic_crops(line_img)

            for word_img, (bx, by, bw, bh) in word_crops_info:
                img_t = self._prepare_single_tensor(word_img)

                # Pełna kaskada (CRNN + CapsNet + Transformer) dla słowa
                meta = self.predict_single_word_refinement(
                    img_t[0],
                    img_t,
                    prefix_context=current_full_context
                )

                raw_word_text = meta.get('capsnet_result', '').strip()

                # Aktualizacja tekstu końcowego i kontekstu dla kolejnych słów
                if self.transformer and raw_word_text:
                    final_text = meta.get('final_result', raw_word_text).strip() or raw_word_text
                    meta['final_result'] = final_text
                    current_full_context = f"{current_full_context} {final_text}".strip()[-50:]
                else:
                    meta['final_result'] = raw_word_text
                    if raw_word_text:
                        current_full_context = f"{current_full_context} {raw_word_text}".strip()[-50:]

                # Kumulujemy statystyki CapsNet dla całej strony
                routed_flag = bool(meta.get('routed_to_capsnet', False))
                changed_cnt = int(meta.get('caps_changed_count', 0))
                forced_lc_cnt = int(meta.get('caps_forced_lc_count', 0))
                if routed_flag:
                    total_routed_words += 1
                total_caps_changes += changed_cnt
                total_caps_forced_lc += forced_lc_cnt

                # Fallback ścieżki audytu, gdy refiner nie zwrócił wpisów
                audit_trail = meta.get('audit_trail') or [
                    {
                        "crnn result:": meta.get('crnn_result', 'N/A'),
                        "crnn+capsnet result:": raw_word_text,
                        "final result:": meta.get('final_result', ''),
                        "routed_to_capsnet": routed_flag,
                        "uncertainty_source": meta.get('uncertainty_source', 'none'),
                        "changed_by_capsnet": changed_cnt > 0,
                        "forced_lc": forced_lc_cnt > 0,
                    }
                ]

                # Uzupełniamy metadane słowa o ramkę i pola diagnostyczne dla UI
                meta.update({
                    'box': (bx, by, bw, bh),
                    'crnn_result': meta.get('crnn_result', ''),
                    'capsnet_result': raw_word_text,
                    'final_result': meta.get('final_result', ''),
                    'routed_to_capsnet': routed_flag,
                    'caps_changed_count': changed_cnt,
                    'caps_forced_lc_count': forced_lc_cnt,
                    'uncertainty_source': meta.get('uncertainty_source', 'none'),
                    'audit_trail': audit_trail
                })

                current_crops.append((word_img, (bx, by, bw, bh)))
                current_metas.append(meta)

        # Podsumowanie diagnostyczne CapsNet dla przetworzonej strony
        if current_metas:
            tqdm.write(
                f"[{now()}] Diagnostyka strony: słowa routowane do CapsNet={total_routed_words}/{len(current_metas)}, "
                f"zmiany CapsNet={total_caps_changes}, wymuszenia '~'={total_caps_forced_lc}"
            )

        return {
            'path': package['path'],
            'shape': current_img.shape[::-1],
            'crops': current_crops,
            'metadatas': current_metas,
            'capsnet_metrics': {
                'routed_words': total_routed_words,
                'total_words': len(current_metas),
                'caps_changed_count': total_caps_changes,
                'caps_forced_lc_count': total_caps_forced_lc,
            }
        }


    @staticmethod
    def _configure_pdf_font(pdf, default_size=12.0):
        """Rejestruje czcionkę TrueType Unicode dla polskich znaków z bezpiecznym fallbackiem do Helvetica."""
        raw_env_font = (os.getenv("PDF_FONT_PATH") or "").strip()
        if len(raw_env_font) >= 2 and raw_env_font[0] == raw_env_font[-1] and raw_env_font[0] in ("'", '"'):
            raw_env_font = raw_env_font[1:-1].strip()

        win_dir = os.environ.get("WINDIR", r"C:\Windows")
        candidates = [
            raw_env_font,
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            os.path.join(win_dir, "Fonts", "DejaVuSans.ttf"),
            os.path.join(win_dir, "Fonts", "arial.ttf"),
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
        try:
            import matplotlib
            candidates.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"))
        except Exception:
            pass

        font_family = "UnicodeSans"
        for font_path in dict.fromkeys(c for c in candidates if c):
            if not os.path.isfile(font_path):
                continue
            try:
                pdf.add_font(font_family, "", font_path)
                pdf.set_font(font_family, size=max(1.0, float(default_size)))
                return font_family, True
            except Exception as e:
                tqdm.write(f"[{now()}] Ostrzeżenie: Nie udało się załadować czcionki PDF ({font_path}): {e}")

        tqdm.write(f"[{now()}] Ostrzeżenie: Brak czcionki TTF Unicode – używam Helvetica (znaki spoza Latin-1 zostaną zastąpione).")
        pdf.set_font("Helvetica", size=max(1.0, float(default_size)))
        return "Helvetica", False


    @staticmethod
    def save_to_pdf(line_crops, metadatas, img_shape, output_path, original_img_path):
        """ Zapis pojedynczej strony do PDF w trybie liniowym z obsługą polskich znaków. """
        h_img, w_img = float(img_shape[0]), float(img_shape[1])
        if w_img <= 0 or h_img <= 0:
            raise ValueError(f"Nieprawidłowe wymiary strony PDF: {img_shape}")

        pdf = FPDF(unit="pt", format=[w_img, h_img])
        pdf.set_margins(0, 0, 0)
        pdf.set_auto_page_break(auto=False)
        pdf.add_page()

        pdf.image(original_img_path, x=0, y=0, w=w_img, h=h_img)
        pdf.set_text_color(0, 0, 255)
        font_family, is_unicode = CRNNInferencePipeline._configure_pdf_font(pdf, default_size=12.0)

        for (_, (bx, by, bw, bh)), meta in zip(line_crops, metadatas):
            text = " ".join(str(meta.get('final_result') or '').splitlines()).strip()
            if not text:
                continue
            if not is_unicode:
                text = text.encode("latin-1", errors="replace").decode("latin-1")

            bw_f, bh_f = float(bw), float(bh)
            if bw_f <= 0 or bh_f <= 0:
                continue

            pdf.set_font(font_family, size=max(1.0, bh_f * 0.75))
            pdf.set_xy(float(bx), float(by))
            pdf.cell(w=bw_f, h=bh_f, text=text, border=0)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        pdf.output(output_path)
        tqdm.write(f'Wygenerowano PDF strony: {output_path}')


    @staticmethod
    def save_book_to_pdf(book_data, output_path):
        """ Scalanie wielu stron tekstu pisanego w jeden plik PDF z obsługą polskich znaków. """
        pdf = FPDF(unit="pt")
        pdf.set_margins(0, 0, 0)
        pdf.set_auto_page_break(auto=False)
        font_family, is_unicode = CRNNInferencePipeline._configure_pdf_font(pdf, default_size=12.0)

        for page in book_data:
            w_img, h_img = float(page['shape'][0]), float(page['shape'][1])
            if w_img <= 0 or h_img <= 0:
                continue

            pdf.add_page(format=(w_img, h_img))
            pdf.image(page['path'], x=0, y=0, w=w_img, h=h_img)
            pdf.set_text_color(0, 0, 255)

            for crop_info, meta in zip(page['crops'], page['metadatas']):
                bx, by, bw, bh = crop_info[1]
                text = " ".join(str(meta.get('final_result') or '').splitlines()).strip()
                if not text:
                    continue
                if not is_unicode:
                    text = text.encode("latin-1", errors="replace").decode("latin-1")

                bw_f, bh_f = float(bw), float(bh)
                if bw_f <= 0 or bh_f <= 0:
                    continue

                pdf.set_font(font_family, size=max(1.0, bh_f * 0.75))
                pdf.set_xy(float(bx), float(by))
                pdf.cell(w=bw_f, h=bh_f, text=text, border=0)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        pdf.output(output_path)
        tqdm.write(f'Zapisano dokument PDF (tryb linii): {output_path}')


    @staticmethod
    def _save_checkpoint_json(data, filename="htr_session_checkpoint.json"):
        """ Zapisuje dotychczasowe poprawki do pliku (bez obrazów, same teksty i koordynaty). """
        try:
            checkpoint_data = []
            for page in data:
                checkpoint_data.append({
                    'path': page['path'],
                    'shape': page['shape'],
                    'metadatas': page['metadatas']
                    # Nie zapisujemy 'crops' (obrazów), bo plik urósłby do kilku GB
                })

            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=4)
        except Exception as e:
            tqdm.write(f'   [Błąd zapisu checkpointu] {e}')


    @staticmethod
    def load_checkpoint(filename="htr_session_checkpoint.json"):
        """ Pozwala wznowić przerwaną sesję. """
        if os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None


    def _ctc_beam_search(self, log_probs, char_images=None, beam_width=3, T=1.4):
        """ Zmodernizowany Beam Search z integracją CapsNet i kalibracją T. """
        # Dzielimy logity przez T przed softmaxem, aby wygładzić pewność modelu
        probs = func.softmax(log_probs.float() / T, dim=-1)

        steps, num_classes = probs.shape
        k_width = min(beam_width, num_classes)
        beams = [(1.0, [])]

        if self.refiner and char_images:
            self.refiner.capsnet.eval()

        for t in range(steps):
            next_beams = []
            p_t = probs[t]

            # Czy CRNN jest niepewny w tym kroku czasowym?
            if p_t.max() < 0.6 and self.refiner and char_images:
                # Próbujemy dopasować obraz znaku do kroku czasowego t
                char_idx = int((t / max(steps, 1)) * len(char_images))
                if char_idx < len(char_images):
                    crop = char_images[char_idx].to(self.device)
                    if crop.dim() == 2:
                        crop = crop.unsqueeze(0).unsqueeze(0)
                    elif crop.dim() == 3:
                        crop = crop.unsqueeze(0)

                    # Dummy tensors dla wywołania CapsNet w locie (zgodne z liczbą klas łącznie z [blank])
                    dummy_ctx = torch.zeros(1, 1024, device=self.device)
                    dummy_conf = torch.zeros(1, device=self.device)  # 0.0, bo to czysta wizja, bez fuzji językowej
                    dummy_probs = torch.zeros(1, len(self.char_list), device=self.device)

                    with torch.no_grad():
                        caps_out = self.refiner.capsnet(
                            crop,
                            word_context=dummy_ctx,
                            confidence=dummy_conf,
                            crnn_probs=dummy_probs
                        )

                    if isinstance(caps_out, dict):
                        caps_logits = caps_out["norms"]
                    elif isinstance(caps_out, (tuple, list)):
                        caps_logits = caps_out[0]
                    else:
                        caps_logits = caps_out

                    caps_p = func.softmax(caps_logits.float() / T, dim=-1).reshape(-1)

                    # 40% CRNN + 60% CapsNet (przy zgodnej liczbie klas)
                    if caps_p.shape == p_t.shape:
                        p_t = (0.4 * p_t) + (0.6 * caps_p)

            # Pobieramy k-najlepszych kandydatów dla obecnego kroku
            topk_p, topk_idx = torch.topk(p_t, k=k_width)

            for score, seq in beams:
                for i in range(k_width):
                    new_score = score * topk_p[i].item()  # Mnożymy prawdopodobieństwa
                    new_seq = seq + [topk_idx[i].item()]
                    next_beams.append((new_score, new_seq))

            # Sortowanie wiązek i przycięcie do beam_width
            next_beams.sort(key=lambda x: x[0], reverse=True)
            beams = next_beams[:beam_width]

        # Usuwanie powtórzeń i znaku Blank
        decoded_candidates = []
        for score, seq in beams:
            decoded = []
            prev = -1
            for idx in seq:
                if idx != prev and idx != 0:
                    char = self.idx_to_char.get(idx, '')
                    if char:
                        decoded.append(char)
                prev = idx

            text = "".join(decoded)

            # Dodajemy do wyników tylko unikalne teksty
            if text not in [x[0] for x in decoded_candidates]:
                decoded_candidates.append((text, score))

        return decoded_candidates


    def _decode_ctc_with_mask(self, logits, timestep_mask=None):
        """ Dekodowanie CTC z automatycznym wstawianiem tagów <unc> dla Transformera. """
        # Przygotowanie danych
        probs = torch.nn.functional.softmax(logits, dim=-1)
        confs, preds = torch.max(probs, dim=-1)
        preds = preds.cpu().numpy()
        confs = confs.cpu().numpy()

        tagged_chars = [] # Tekst z <unc>... </unc>
        plain_chars = []  # Czysty tekst z zachowanymi spacjami
        res_confs = []

        words_data = []
        current_word = ""
        current_word_confs = []
        current_word_dubious = False

        prev = 0 # Indeks 0 to na sztywno [blank]

        for t, p in enumerate(preds):
            # Wykryto nową aktywację znaku (nie blank i inny niż poprzednia klatka)
            if p != 0 and p != prev:
                char = self.idx_to_char.get(p, '?')
                is_uncertain = bool(timestep_mask[t]) if timestep_mask is not None else False

                plain_chars.append(char)
                res_confs.append(confs[t])

                # Budowa wersji otagowanej dla bezpiecznej korekty Transformera
                tagged_val = f"<unc>{char}</unc>" if is_uncertain else char
                tagged_chars.append(tagged_val)

                # Spacja domyka zbierane słowo, ale zostaje w tekście głównym
                if char == ' ':
                    if current_word:
                        words_data.append({
                            'word': current_word,
                            'confidence': sum(current_word_confs) / len(current_word_confs),
                            'is_dubious': current_word_dubious
                        })
                        current_word, current_word_confs, current_word_dubious = "", [], False
                else:
                    # Dodajemy literę do aktualnie budowanego wyrazu
                    current_word += char
                    current_word_confs.append(confs[t])
                    if is_uncertain: 
                        current_word_dubious = True

            # Kontynuacja tego samego znaku (stabilizacja i scalanie klatek w osi czasu CTC)
            elif p != 0 and p == prev and len(plain_chars) > 0:
                is_uncertain = bool(timestep_mask[t]) if timestep_mask is not None else False

                # Jeśli choć jedna klatka składowa znaku jest niepewna, cały znak otrzymuje tag
                if is_uncertain:
                    char = plain_chars[-1]
                    tagged_chars[-1] = f"<unc>{char}</unc>"
                    current_word_dubious = True

                # Aktualizujemy pewność znaku (bierzemy najgorszą/najniższą pewność z klatek składowych)
                res_confs[-1] = min(res_confs[-1], confs[t])
                if current_word and plain_chars[-1] != ' ':
                    current_word_confs[-1] = min(current_word_confs[-1], confs[t])

            prev = p

        # Zamknięcie ostatniego wyrazu w linii (jeśli linia nie kończyła się spacją)
        if current_word:
            words_data.append({
                'word': current_word,
                'confidence': sum(current_word_confs) / len(current_word_confs),
                'is_dubious': current_word_dubious
            })

        return "".join(tagged_chars), "".join(plain_chars), res_confs, words_data


    def load_onnx_if_exists(self):
        """ Ładuje sesję ONNX, jeśli plik jest dostępny na dysku. """
        if os.path.exists(self.onnx_path):
            try:
                # Ustawiamy CUDA, jeśli jest dostępna, inaczej CPU
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                self.ort_session = ort.InferenceSession(self.onnx_path, providers=providers)
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Szybka ścieżka ONNX aktywowana.")
            except Exception as e:
                tqdm.write(f'Błąd ładowania ONNX: {e}')


    def predict_word_fast(self, image_tensor):
        """ Szybka inferencja przez ONNX dla pojedynczych wywołań z UI. """
        if self.ort_session is None:
            # Fallback do PyTorcha, jeśli ONNX z jakiegoś powodu nie ma
            return self.model(image_tensor)[0]

        # ONNX oczekuje numpy, nie tensora PyTorch
        inputs = {self.ort_session.get_inputs()[0].name: image_tensor.cpu().numpy()}
        logits = self.ort_session.run(None, inputs)[0]
        return torch.tensor(logits).to(self.device)


    def encode(self, char):
        """ Mapuje znak na indeks dla tunera. """
        # Odwracamy słownik idx_to_char lub używamy char_list
        char_to_idx = {v: k for k, v in self.idx_to_char.items()}
        return char_to_idx.get(char, None)


    def get_num_classes(self):
        # Już nie +1, bo w idx_to_char mamy [blank] jako indeks 0
        return len(self.char_list)


def upload_trained_artifacts_to_hf(model_artifacts, dataset_root=None):
    """ Opcjonalnie wysyła wytrenowane wagi (oraz wybrane zbiory przy HF_UPLOAD_DATA=1) na Hugging Face. """
    import fnmatch
    import os

    def _clean_env(name, default=""):
        """ Pobiera zmienną środowiskową i usuwa cudzysłowy, jeśli są obecne. """
        val = (os.getenv(name) or default).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1].strip()
        return val

    truthy = ("1", "true", "yes", "on")
    upload_enabled = (
        _clean_env("ENABLE_HF_UPLOAD", "0").lower() in truthy
        or _clean_env("UPLOAD_TO_HF", "0").lower() in truthy
    )
    if not upload_enabled:
        return False

    model_repo_id = _clean_env("HF_MODEL_REPO_ID") or _clean_env("HF_REPO_ID")
    upload_data = _clean_env("HF_UPLOAD_DATA", "0").lower() in truthy
    dataset_repo_id = _clean_env("HF_DATASET_REPO_ID")
    hf_token = _clean_env("HF_TOKEN") or None
    is_private = _clean_env("HF_PRIVATE", "1").lower() not in ("0", "false", "no", "off")

    if not model_repo_id and not (upload_data and dataset_repo_id):
        tqdm.write(
            f"[{now()}] [WARN] ENABLE_HF_UPLOAD=1, ale brak HF_MODEL_REPO_ID / HF_REPO_ID "
            "(oraz HF_DATASET_REPO_ID przy HF_UPLOAD_DATA=1) – pomijam upload."
        )
        return False

    try:
        from huggingface_hub import HfApi
    except ImportError:
        tqdm.write(f"[{now()}] [WARN] Brak biblioteki huggingface_hub – pomijam upload na Hugging Face.")
        return False

    ignore_patterns = ["*.tmp", "__pycache__/*", "**/__pycache__/*", "*.pyc", ".DS_Store"]

    def _has_uploadable_content(path):
        if path.is_file():
            try:
                return path.stat().st_size > 0
            except OSError:
                return False
        if path.is_dir():
            for item in path.rglob("*"):
                if not item.is_file() or item.is_symlink():
                    continue
                rel = item.relative_to(path)
                if "__pycache__" in rel.parts:
                    continue
                if any(
                    fnmatch.fnmatch(rel.name, pat) or fnmatch.fnmatch(rel.as_posix(), pat)
                    for pat in ignore_patterns
                ):
                    continue
                try:
                    if item.stat().st_size > 0:
                        return True
                except OSError:
                    continue
        return False

    api = HfApi(token=hf_token)
    uploaded_any = False
    had_error = False

    def _upload_items(repo_id, repo_type, items):
        nonlocal uploaded_any, had_error
        valid_items = [(p, remote) for p, remote in items if p is not None and _has_uploadable_content(p)]
        if not valid_items:
            tqdm.write(f"[{now()}] [INFO] Brak niepustych plików do wysłania do {repo_id} ({repo_type}).")
            return

        try:
            api.create_repo(repo_id=repo_id, repo_type=repo_type, private=is_private, exist_ok=True)
        except Exception as e:
            had_error = True
            tqdm.write(
                f"[{now()}] [ERROR] Nie udało się utworzyć/zweryfikować repozytorium HF {repo_id} "
                f"({repo_type}): {e} (sprawdź HF_TOKEN)."
            )
            return

        for local_path, remote_path in valid_items:
            try:
                if local_path.is_file():
                    api.upload_file(
                        path_or_fileobj=str(local_path),
                        path_in_repo=remote_path,
                        repo_id=repo_id,
                        repo_type=repo_type,
                        commit_message=f"Upload {local_path.name}",
                    )
                else:
                    api.upload_folder(
                        folder_path=str(local_path),
                        path_in_repo=remote_path,
                        repo_id=repo_id,
                        repo_type=repo_type,
                        ignore_patterns=ignore_patterns,
                        commit_message=f"Upload folder {local_path.name}",
                    )
                uploaded_any = True
                tqdm.write(f"[{now()}] [INFO] Wysłano na HF ({repo_type}): {repo_id}/{remote_path}")
            except Exception as e:
                had_error = True
                tqdm.write(f"[{now()}] [ERROR] Błąd wysyłania {local_path.name} do {repo_id}: {e}")

    if model_repo_id:
        model_items = []
        subdir_map = {"CRNN": "hwr", "CapsNet": "hcr", "Transformer": "transformer"}
        for name, raw_path in model_artifacts.items():
            if not raw_path:
                continue
            local_path = Path(raw_path)
            if not local_path.exists():
                continue
            subdir = subdir_map.get(name, name.lower())
            if local_path.is_file():
                remote_path = f"output_data/checkpoints/{subdir}/{local_path.name}"
            else:
                remote_path = f"output_data/checkpoints/{subdir}"
            model_items.append((local_path, remote_path))
        _upload_items(model_repo_id, "model", model_items)

    if upload_data and dataset_repo_id and dataset_root is not None:
        root_path = Path(dataset_root)
        dataset_items = [
            (root_path / "clean_dataset_processed.h5", "clean_dataset_processed.h5"),
            (root_path / "clean_corpus.txt", "clean_corpus.txt"),
            (root_path / "transformer_train_pl_pages.json", "transformer_train_pl_pages.json"),
            (root_path / "dataset.npz", "dataset.npz"),
        ]
        _upload_items(dataset_repo_id, "dataset", dataset_items)

    return uploaded_any and not had_error


if __name__ == "__main__":
    tqdm.write(f'[{now()}] Urządzenie: {DEVICE}')
    tqdm.write(f'[{now()}] Zalogowano użytkownika: {getpass.getuser()}')
    tqdm.write(f'[{now()}] Folder roboczy: {BASE_DIR}')

    # Sprawdzamy dostępność wag modeli i raportujemy status
    crnn_path = Path(CRNN_WEIGHTS_PATH) if CRNN_WEIGHTS_PATH else None
    caps_path = Path(CAPS_WEIGHTS_PATH) if CAPS_WEIGHTS_PATH else None
    transformer_path = Path(TRANSFORMER_PATH) if TRANSFORMER_PATH else None

    # Tworzymy słownik ścieżek do artefaktów modeli
    artifact_paths = {
        "CRNN": crnn_path,
        "CapsNet": caps_path,
        "Transformer": transformer_path,
    }

    # Sprawdzamy, czy pliki wag istnieją i raportujemy status
    weights_check = {
        name: bool(path and path.exists())
        for name, path in artifact_paths.items()
    }

    # Wyświetlamy status wag modeli w konsoli
    for model_name, exists in weights_check.items():
        status = "OK" if exists else "BRAK PLIKU"
        tqdm.write(f'[{now()}] Status wag {model_name}: {status}')

    # Na koniec próbujemy wysłać wytrenowane artefakty na Hugging Face, jeśli ENABLE_HF_UPLOAD=1
    upload_trained_artifacts_to_hf(artifact_paths, dataset_root=Path(BASE_DIR) if BASE_DIR else None)

    tqdm.write('Aplikacja gotowa do obsługi żądań przez Backend.py.')

"""
PROJECT_DIR="$HOME/HCR"
cd "$PROJECT_DIR"

if [ -f "$PROJECT_DIR/.env" ]; then
  set -a
  source "$PROJECT_DIR/.env"
  set +a
fi

HF_TOKEN_VAL="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
ENV_FLAG=""
[ -f "$PROJECT_DIR/.env" ] && ENV_FLAG="--env-file $PROJECT_DIR/.env"

docker rm -f trening_htr 2>/dev/null || true
docker compose up -d

gnome-terminal --title="Monitor GPU & Docker" -- bash -c "watch -n 1 'nvidia-smi; echo \"\"; docker ps --format \"table {{.Names}}\t{{.Status}}\"'; exec bash" &

systemd-inhibit docker run -it --rm --name trening_htr \
     --gpus all \
     --ipc=host \
     --network hcr_htr-network \
     --shm-size=16gb \
     $ENV_FLAG \
     -e PYTHONUNBUFFERED=1 \
     -e PYTHONPATH=/app \
     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     -e HF_TOKEN="$HF_TOKEN_VAL" \
     -e HUGGING_FACE_HUB_TOKEN="$HF_TOKEN_VAL" \
     -e HF_HUB_VERBOSITY=error \
     -e HF_HUB_DISABLE_IMPLICIT_TOKEN=0 \
     -e MONGO_URL="mongodb://htr_mongo:27017" \
     -e REDIS_HOST="htr_redis" \
     -e REDIS_URL="redis://htr_redis:6379/0" \
     -e MINIO_URL="minio:9000" \
     -v "$HOME/.cache/torch:/root/.cache/torch" \
     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
     -v "$PROJECT_DIR:/app" \
     -v "$PROJECT_DIR/Data:/app/Data:rw" \
     htr-worker:v6 \
     python3 -B run_all.py
"""
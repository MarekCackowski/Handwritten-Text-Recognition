import os
import sys

# Ścieżki projektu i import współdzielonych klas
PROJECT_ROOT = (
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if os.path.basename(os.path.dirname(__file__)) in ("Analisis", "Analysis")
    else os.getcwd()
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from collections import Counter
import difflib
import json
import cv2 as cv
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyctcdecode import build_ctcdecoder
import seaborn as sns
import torch
from tqdm import tqdm
import inspect

from Analisis.HTRVocabulary import HTRVocabulary
from Models.ResNetCRNNWordRecognition import ResNetCRNN


# Konfiguracja globalna
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 568
BATCH_SIZE = 16
LOW_CONFIDENCE_CHAR_LIMIT = 0.80

BASE_DIR = os.getenv("BASE_DIR", os.path.join(PROJECT_ROOT, "data"))
OUTPUT_ROOT = os.getenv("OUTPUT_DIR", os.path.join(PROJECT_ROOT, "output_data"))

H5_DATABASE_PATH = (
    os.path.join(BASE_DIR, "clean_dataset_processed.h5")
    if os.path.exists(os.path.join(BASE_DIR, "clean_dataset_processed.h5"))
    else os.path.join(BASE_DIR, "ocr_dataset_binary.h5")
)
CHECKPOINT_PATH = os.path.join(OUTPUT_ROOT, "checkpoints", "hwr", "WordLevelResNetCRNN.pth")
LM_PATH = os.path.join(OUTPUT_ROOT, "english_3gram.binary")
VOCAB_CACHE_FILE = os.path.join(OUTPUT_ROOT, "vocab_cache.json")
OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "visual_debug_output")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def calculate_char_confidences(preds: torch.Tensor):
    """Oblicza listy prawdopodobieństw znaków dla każdej próbki w partii."""
    probs = preds.cpu().exp()
    max_probs, max_indices = torch.max(probs, dim=2)
    max_probs = max_probs.permute(1, 0)
    max_indices = max_indices.permute(1, 0)

    batch_conf_lists = []
    for i in range(max_probs.size(0)):
        indices = max_indices[i]
        probs_seq = max_probs[i]
        batch_conf_lists.append([probs_seq[t].item() for t in range(len(indices)) if indices[t] != 0])
    return batch_conf_lists


def preprocess_word_image(image: np.ndarray) -> torch.Tensor:
    """ Skaluje wycinek słowa z zachowaniem proporcji, dopełnia marginesem i normalizuje. """
    if image.ndim == 3:
        image = image[:, :, 0] if image.shape[-1] == 1 else cv.cvtColor(image, cv.COLOR_RGB2GRAY)

    if image.dtype != np.uint8:
        max_val = float(image.max()) if image.size > 0 else 0.0
        image = (
            (image * 255.0).clip(0, 255).astype(np.uint8)
            if max_val <= 1.0
            else image.clip(0, 255).astype(np.uint8)
        )

    h_o, w_o = image.shape[:2]
    if h_o == 0 or w_o == 0:
        padded = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.uint8)
    else:
        ratio = w_o / float(h_o)
        new_w = max(1, min(int(round(IMAGE_HEIGHT * ratio)), IMAGE_WIDTH))
        resized = cv.resize(image, (new_w, IMAGE_HEIGHT))
        padded = (
            cv.copyMakeBorder(resized, 0, 0, 0, IMAGE_WIDTH - new_w, cv.BORDER_CONSTANT, value=255)
            if new_w < IMAGE_WIDTH
            else resized
        )

    tensor = torch.from_numpy(padded).float().unsqueeze(0) / 255.0
    return (tensor - 0.5) / 0.5


class HTRHDF5Dataset(torch.utils.data.Dataset):
    """ Zbiór walidacyjny wczytywany leniwie z pliku HDF5."""

    def __init__(self, h5_path, split):
        self.h5_path = h5_path
        self.h5_file = None
        self.split = split
        with h5py.File(h5_path, "r") as f:
            self.labels = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f[f"{split}/labels"][:]]
        self.length = len(self.labels)

    def __getitem__(self, idx):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r", swmr=True)
        raw = self.h5_file[f"{self.split}/images"][idx]
        tensor_img = preprocess_word_image(raw)
        page_id = str(idx // 50)
        return tensor_img, self.labels[idx], page_id

    def __len__(self):
        return self.length

    def __del__(self):
        if self.h5_file is not None:
            try:
                self.h5_file.close()
            except Exception:
                pass


def simple_collate(batch):
    images, raw_labels, page_ids = zip(*batch)
    return torch.stack(images), list(raw_labels), list(page_ids)


def count_errors(true_text, pred_text, counter_dict):
    matcher = difflib.SequenceMatcher(None, true_text, pred_text)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            t_sub = true_text[i1:i2]
            p_sub = pred_text[j1:j2]
            if len(t_sub) == 1 and len(p_sub) == 1:
                counter_dict[(t_sub, p_sub)] += 1


def plot_confusion_heatmap(substitutions_counter, title, filename):
    """ Generuje i zapisuje mapę ciepła (macierz pomyłek) dla najczęstszych substytucji znaków. """
    if not substitutions_counter:
        return
    data = [{"Rzeczywisty": t, "Przewidziany": p, "Liczba": c} for (t, p), c in substitutions_counter.items()]
    df = pd.DataFrame(data)
    if df.empty:
        return

    top_n = 25
    top_true = df.groupby("Rzeczywisty")["Liczba"].sum().nlargest(top_n).index
    top_pred = df.groupby("Przewidziany")["Liczba"].sum().nlargest(top_n).index
    df_filtered = df[df["Rzeczywisty"].isin(top_true) & df["Przewidziany"].isin(top_pred)]

    heatmap_data = df_filtered.pivot_table(
        index="Rzeczywisty", columns="Przewidziany", values="Liczba", fill_value=0
    ).astype(int)

    plt.figure(figsize=(12, 10))
    sns.heatmap(heatmap_data, annot=True, fmt="d", cmap="Reds", square=True)
    plt.title(title)
    plt.ylabel("Znak rzeczywisty")
    plt.xlabel("Znak przewidziany")

    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


def print_diff_report(raw_subs, fixed_subs):
    """ Wypisuje raport zmian liczby błędów substytucji przed i po korekcji. """
    all_errors = set(raw_subs.keys()) | set(fixed_subs.keys())
    if not all_errors:
        tqdm.write("Brak błędów substytucji!")
        return

    tqdm.write(f"{'TYP BŁĘDU':<30} | {'PRZED':<8} | {'PO':<8} | {'ZMIANA'}")

    sorted_fixes = sorted(all_errors, key=lambda k: (raw_subs.get(k, 0) - fixed_subs.get(k, 0)), reverse=True)
    sorted_regressions = sorted(all_errors, key=lambda k: (fixed_subs.get(k, 0) - raw_subs.get(k, 0)), reverse=True)

    tqdm.write("POPRAWY (BŁĘDY ZREDUKOWANE PO KOREKCJI)")
    count = 0
    for k in sorted_fixes:
        before = raw_subs.get(k, 0)
        after = fixed_subs.get(k, 0)
        if before > after:
            tqdm.write(f"{f'{k[0]} -> {k[1]}':<30} | {before:<8} | {after:<8} | -{before - after}")
            count += 1
            if count >= 15:
                break

    tqdm.write("REGRESJE (POMYŁKI MODELI ODPOWIEDZIALNYCH ZA POPRAWĘ)")
    count = 0
    for k in sorted_regressions:
        before = raw_subs.get(k, 0)
        after = fixed_subs.get(k, 0)
        if after > before:
            tqdm.write(f"{f'{k[0]} -> {k[1]}':<30} | {before:<8} | {after:<8} | +{after - before}")
            count += 1
            if count >= 15:
                break

    total_fixed_count = sum(max(0, raw_subs[k] - fixed_subs.get(k, 0)) for k in all_errors)
    total_regressed_count = sum(max(0, fixed_subs.get(k, 0) - raw_subs.get(k, 0)) for k in all_errors)

    tqdm.write("PODSUMOWANIE POTOKU")
    tqdm.write(f"Naprawione błędy:  {total_fixed_count}")
    tqdm.write(f"Nowe błędy:        {total_regressed_count}")
    tqdm.write(f"POPRAWA NETTO:     {total_fixed_count - total_regressed_count}")


def decode_ctc_batch(outputs: torch.Tensor, vocabulary: HTRVocabulary, lm_path_file=None, unigrams=None, beam_width=5):
    """ Dekoduje partię logitów/log-probs CTC [T, B, C] przez pyctcdecode z opcjonalnym modelem językowym. """
    labels = [""] + list(vocabulary.characters)
    lm_path = lm_path_file if (lm_path_file and os.path.exists(lm_path_file)) else None
    decoder = build_ctcdecoder(labels, kenlm_model_path=lm_path, unigrams=unigrams, alpha=0.5, beta=1.0)
    probs = torch.softmax(outputs.detach().float(), dim=-1).permute(1, 0, 2).cpu().numpy()
    return [decoder.decode(prob, beam_width=beam_width).strip() for prob in probs]


def analyze_before_after(loader, model, vocabulary, device, lm_path_file=None, unigrams=None, in_channels=1):
    """ Analizuje pomyłki substytucji znaków na zbiorze walidacyjnym przed ewentualną korektą. """
    model.eval()
    raw_subs = Counter()
    fixed_subs = Counter()

    tqdm.write("Uruchamianie surowej inferencji i dekodowania CTC.")
    with torch.inference_mode():
        for imgs, raw_texts, _ in tqdm(loader, ncols=100, leave=False):
            imgs = imgs.to(device)
            if in_channels == 2 and imgs.size(1) == 1:
                imgs = imgs.repeat(1, 2, 1, 1)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                preds = model(imgs)

            decoded_raw = decode_ctc_batch(
                preds, vocabulary=vocabulary, lm_path_file=lm_path_file, unigrams=unigrams
            )
            for true_text, pred_text in zip(raw_texts, decoded_raw):
                count_errors(true_text, pred_text, raw_subs)
                count_errors(true_text, pred_text, fixed_subs)

    return raw_subs, fixed_subs


def _resolve_num_workers() -> int:
    """ Zwraca bezpieczną liczbę workerów DataLoader bez zależności od usuniętego run_all. """
    env_workers = os.getenv("NUM_WORKERS")
    if env_workers is not None:
        try:
            return max(0, int(env_workers))
        except ValueError:
            pass
    cpu_count = os.cpu_count() or 1
    return max(0, min(4, cpu_count // 2))


if __name__ == "__main__":
    if not os.path.exists(CHECKPOINT_PATH):
        tqdm.write(f"Brak checkpointu CRNN: {CHECKPOINT_PATH}. Pomijam analizę błędów.")
        sys.exit(0)

    if not os.path.exists(H5_DATABASE_PATH):
        tqdm.write(f"Brak bazy HDF5: {H5_DATABASE_PATH}. Pomijam analizę błędów.")
        sys.exit(0)

    with h5py.File(H5_DATABASE_PATH, "r") as hf:
        target_split = "val" if "val" in hf else ("test" if "test" in hf else None)
    if not target_split:
        tqdm.write(f"Brak zbioru 'val' ani 'test' w {H5_DATABASE_PATH}. Pomijam analizę błędów.")
        sys.exit(0)

    # Inicjalizacja modelu CRNN i dekodera CTC
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    raw_chars = ckpt.get("char_list") if isinstance(ckpt, dict) else None

    # Inicjalizacja słownika HTR i modelu CRNN
    vocabulary = HTRVocabulary(characters=tuple(raw_chars)) if raw_chars else HTRVocabulary.default_polish_htr()
    in_channels = int(state_dict["cnn.0.weight"].shape[1]) if "cnn.0.weight" in state_dict else 1

    # Inicjalizacja dekodera CTC Beam Search z opcjonalnym modelem językowym
    crnn_params = inspect.signature(ResNetCRNN.__init__).parameters
    if "in_channels" in crnn_params:
        model = ResNetCRNN(vocabulary.num_classes, in_channels=in_channels).to(DEVICE)
    else:
        model = ResNetCRNN(vocabulary.num_classes).to(DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Inicjalizacja korektora błędów i dekodera CTC Beam Search
    unigrams = None
    if os.path.exists(VOCAB_CACHE_FILE):
        with open(VOCAB_CACHE_FILE, "r", encoding="utf-8") as f:
            unigrams = json.load(f)

    # Uruchomienie analizy błędów na całym zbiorze walidacyjnym
    val_dataset = HTRHDF5Dataset(H5_DATABASE_PATH, target_split)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=_resolve_num_workers(),
        collate_fn=simple_collate,
        pin_memory=(DEVICE.type == "cuda"),
    )

    raw_counts, fixed_counts = analyze_before_after(
        val_loader,
        model,
        vocabulary,
        DEVICE,
        lm_path_file=LM_PATH,
        unigrams=unigrams,
        in_channels=in_channels,
    )

    # Wyświetlenie raportu różnic i wygenerowanie macierzy pomyłek przed i po korekcji
    print_diff_report(raw_counts, fixed_counts)
    plot_confusion_heatmap(raw_counts, "Macierz pomyłek przed korektą", "heatmap_BEFORE.png")
    plot_confusion_heatmap(fixed_counts, "Macierz pomyłek po korekcie", "heatmap_AFTER.png")
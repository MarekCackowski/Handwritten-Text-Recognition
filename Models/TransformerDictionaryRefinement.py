import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ.setdefault("MLFLOW_TRACKING_URI", "file:///app/output_data/mlruns")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "Transformer_Semantic_Refiner")

try:
    import mlflow
    _mlflow_uri = os.environ["MLFLOW_TRACKING_URI"]
    _mlflow_exp = os.environ["MLFLOW_EXPERIMENT_NAME"]
    mlflow.set_tracking_uri(_mlflow_uri)
    mlflow.search_experiments(max_results=1)
    mlflow.set_experiment(_mlflow_exp)
except Exception as e:
    _fallback_uri = "file:///app/output_data/mlruns"
    os.environ["MLFLOW_TRACKING_URI"] = _fallback_uri
    try:
        import mlflow
        mlflow.set_tracking_uri(_fallback_uri)
        mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    except Exception:
        pass
    print(f"Serwer MLflow niedostępny ({e}). Przełączam zapis na {_fallback_uri}.")

import difflib
import json
import random
import re
import time
from pathlib import Path

import Levenshtein
import cv2 as cv
import numpy as np

import torch
from torch.utils.data import random_split

from datasets import load_dataset
from evaluate import load
from spellchecker import SpellChecker
from tqdm import tqdm
from functools import partial


from transformers import (
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    TrainerCallback, 
    T5ForConditionalGeneration, 
    ByT5Tokenizer, 
    DataCollatorForSeq2Seq, 
    EarlyStoppingCallback
)
from peft import get_peft_model, LoraConfig, TaskType, PeftModel


# Zależności wewnątrzprojektowe
BASE_DIR = os.getenv("BASE_DIR", "/app/Data")
CHECKPOINT_BASE = "/app/output_data/checkpoints"
MATRIX_DIR = Path(CHECKPOINT_BASE) / "hcr"
SEED = 42

# Tworzymy katalogi cache dla macierzy pomyłek i par kontekstowych, aby przyspieszyć proces selekcji regionów niepewnych
CACHE_DIR = os.path.join(CHECKPOINT_BASE, "refiner_cache")
CACHE_PAIRS = os.path.join(CACHE_DIR, "real_context_pairs.json")
CACHE_MATRIX = os.path.join(CACHE_DIR, "confusion_matrix.npy")
os.makedirs(CACHE_DIR, exist_ok=True)

MODEL_NAME = "google/byt5-base"
OUTPUT_DIR = os.path.join(CHECKPOINT_BASE, "transformer", "byt5_htr_refiner_final")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN_MEMORY = DEVICE.type == 'cuda'

if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = True

# Tokeny sygnalizujące niepewność i kontekst w danych treningowych
UNC_START = "<unc>"
UNC_END = "</unc>"
SPECIAL_TOKENS = (UNC_START, UNC_END, "<pl>", "<en>")


def _ensure_special_tokens(tokenizer: ByT5Tokenizer) -> list[str]:
    """ Rejestruje brakujące tokeny specjalne w stałej kolejności bez nadpisywania bajtów ASCII i istniejących tokenów. """
    vocab = tokenizer.get_vocab()
    missing_tokens = [tok for tok in SPECIAL_TOKENS if tok not in vocab]
    if missing_tokens:
        raw_existing = tokenizer.special_tokens_map.get("additional_special_tokens") or []
        existing_special = [raw_existing] if isinstance(raw_existing, str) else list(raw_existing)
        existing_str = {str(t) for t in existing_special}
        merged_special = existing_special + [tok for tok in missing_tokens if tok not in existing_str]
        tokenizer.add_special_tokens({"additional_special_tokens": merged_special})
    return missing_tokens


def now():
    """ Zwraca aktualny czas w formacie HH:MM:SS dla logów. """
    return time.strftime('%H:%M:%S')


def seed_everything(seed):
    """ Ustawia ziarno losowości dla wszystkich bibliotek w celu zapewnienia powtarzalności wyników. """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EpochProgressCallback(TrainerCallback):
    """Aktualizuje pasek postępu epok dla Seq2SeqTrainer z zachowaniem logów w konsoli."""
    def __init__(self, stage_name: str = "ByT5 Refiner"):
        self.stage_name = stage_name
        self.bar = None
        self.total_epochs = 1
        self.last_logged_epoch = 0

    def on_train_begin(self, args, state, control, **kwargs):
        """ Inicjalizuje pasek postępu epok na początku treningu."""
        self.total_epochs = max(1, int(round(args.num_train_epochs)))
        initial_ep = min(self.total_epochs, max(0, int(round(state.epoch or 0.0))))
        self.last_logged_epoch = initial_ep
        bar_factory = globals().get("epoch_progress_bar")
        if callable(bar_factory):
            self.bar = bar_factory(
                range(initial_ep, self.total_epochs),
                total_epochs=self.total_epochs,
                stage_name=self.stage_name,
                initial=initial_ep,
            )
        else:
            self.bar = tqdm(
                total=self.total_epochs,
                initial=initial_ep,
                desc=f"{self.stage_name} | Epoka {min(self.total_epochs, initial_ep + 1)}/{self.total_epochs}",
                unit="ep",
                dynamic_ncols=True,
            )

    def on_epoch_begin(self, args, state, control, **kwargs):
        """ Aktualizuje opis paska postępu na początku każdej epoki."""
        if self.bar is None:
            return
        current_ep = min(self.total_epochs, int(state.epoch or 0) + 1)
        self.bar.set_description_str(f"{self.stage_name} | Epoka {current_ep}/{self.total_epochs}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        """ Aktualizuje postfiks paska postępu po każdym logowaniu."""
        if self.bar is None or not logs:
            return
        postfix = {}
        if "loss" in logs:
            postfix["loss"] = f"{logs['loss']:.4f}"
        if "eval_cer" in logs:
            postfix["cer"] = f"{logs['eval_cer']:.4f}"
        elif "eval_loss" in logs:
            postfix["val"] = f"{logs['eval_loss']:.4f}"
        if postfix:
            self.bar.set_postfix(**postfix)

    def on_epoch_end(self, args, state, control, **kwargs):
        """ Aktualizuje pasek postępu po zakończeniu każdej epoki."""
        if self.bar is None:
            return
        completed_ep = min(self.total_epochs, max(self.last_logged_epoch + 1, int(round(state.epoch or 0.0))))
        steps_to_advance = max(0, completed_ep - self.last_logged_epoch)
        if steps_to_advance > 0:
            self.bar.update(steps_to_advance)
            self.last_logged_epoch = completed_ep

    def on_train_end(self, args, state, control, **kwargs):
        """ Zamyka pasek postępu po zakończeniu treningu."""
        if self.bar is not None:
            remaining = self.total_epochs - self.last_logged_epoch
            if remaining > 0:
                self.bar.update(remaining)
            self.bar.close()
            self.bar = None


class TransformerRefiner:
    """ Klasa implementująca model transformer do poprawy słów wykrytych przez modele. Obsługuje język polski i angielski.
        Polski nie jest używany przez CRNN, więc jego poprawa jest dość problematyczna. """
    def __init__(self, model_path, device, author_id="default_user", language='pl'):
        self.device = device
        self.language = language
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Ładowanie modelu językowego ByT5 ({self.language.upper()}).")

        resolved_path = model_path if os.path.exists(model_path) else MODEL_NAME
        if resolved_path != model_path:
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] Brak modelu w {model_path} — ładuję bazowy {MODEL_NAME}.")

       # Ładowanie tokenizatora z tokenami specjalnymi
        self.tokenizer = ByT5Tokenizer.from_pretrained(resolved_path)
        _ensure_special_tokens(self.tokenizer)

        # Bezpieczna precyzja dla ByT5 (float16 powoduje przepełnienie i NaN w generacji)
        model_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32

        # Lista profili użytkowników
        self.loaded_adapters = []

        # Ładowanie wytrenowanego modelu
        if os.path.exists(os.path.join(resolved_path, "adapter_config.json")):
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] Ładowanie adaptera LoRA dla ByT5.")
            base_model = _load_byt5_for_seq2seq(
                MODEL_NAME,
                len(self.tokenizer),
                torch_dtype=model_dtype,
            )
            self.model = PeftModel.from_pretrained(base_model, resolved_path).to(self.device)
            self.loaded_adapters.append("default")
        else:
            self.model = _load_byt5_for_seq2seq(
                resolved_path,
                len(self.tokenizer),
                torch_dtype=model_dtype,
            ).to(self.device)
        self.model.eval()

        # Pamięć trwała autora (Słownikowa)
        author_mem_cls = globals().get("PersistentAuthorMemory")
        self.author_memory = author_mem_cls(author_id) if author_mem_cls is not None else None

        # Cache do optymalizacji powtarzających się błędów
        self._correction_cache = {}
        self.cache_size = 512

        # Słownik dla szybkiej weryfikacji zależny od wybranego języka
        try:
            self.spell = SpellChecker(language=self.language)
        except ValueError:
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] Brak słownika dla języka '{self.language}'. SpellChecker wyłączony.")
            self.spell = None

    def set_user_expert(self, user_id):
        """ Dynamicznie przełącza wagi LoRA oraz bazę wiedzy autora w locie. """
        adapter_name = f"adapter_{user_id}"
        adapter_dir = f"/app/user_data/{user_id}/lora_weights"

        # Czyszczenie cache przy zmianie profilu autora, aby nie zwracać predykcji z innego adaptera
        self._correction_cache.clear()

        # Przełączamy pamięć słownikową
        author_mem_cls = globals().get("PersistentAuthorMemory")
        self.author_memory = author_mem_cls(user_id) if author_mem_cls is not None else None

        if not os.path.exists(adapter_dir):
            if isinstance(self.model, PeftModel):
                self.model.disable_adapter_layers()
            return

        # Jeśli model bazowy nie jest jeszcze opakowany w PeftModel, inicjalizujemy go pierwszym adapterem
        if not isinstance(self.model, PeftModel):
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_dir,
                adapter_name=adapter_name,
            ).to(self.device)
            self.model.eval()
            self.loaded_adapters.append(adapter_name)
        elif adapter_name not in self.loaded_adapters:
            self.model.load_adapter(adapter_dir, adapter_name=adapter_name)
            self.loaded_adapters.append(adapter_name)

        # Aktywacja wag konkretnego użytkownika
        self.model.enable_adapter_layers()
        self.model.set_adapter(adapter_name)

    def refine(self, noisy_text, prefix_context="", context_text=None):
        """ Główna metoda korekty semantycznej z mechanizmem Cache. """
        if not noisy_text or not noisy_text.strip():
            return noisy_text

        raw_ctx = context_text if context_text is not None else prefix_context
        resolved_context = (raw_ctx if raw_ctx is not None else "").strip()
        clean_ctx = re.sub(r"<(pl|en)>", "", resolved_context).strip()

        # Budżet kontekstu w bajtach UTF-8, aby limit 512 bajtów ByT5 nie uciął końca noisy_text
        noisy_bytes = len(noisy_text.encode("utf-8"))
        max_ctx_bytes = max(0, min(220, 512 - 36 - noisy_bytes))
        if len(clean_ctx.encode("utf-8")) > max_ctx_bytes:
            raw_tail = clean_ctx.encode("utf-8")[-max_ctx_bytes:] if max_ctx_bytes > 0 else b""
            tail = raw_tail.decode("utf-8", errors="ignore")
            first_space = tail.find(" ")
            clean_ctx = tail[first_space + 1:].lstrip() if first_space != -1 else tail.lstrip()

        # Mechanizm cache dla powtarzających się błędów w tym samym kontekście
        cache_key = (noisy_text, clean_ctx)
        if cache_key in self._correction_cache:
            return self._correction_cache[cache_key]

        lang_tag = f"<{self.language}>"
        full_context = f"{lang_tag} {clean_ctx}" if clean_ctx else lang_tag

        if self.language == 'pl':
            full_prompt = f"kontekst: {full_context} popraw ocr: {noisy_text}"
        else:
            full_prompt = f"context: {full_context} fix ocr: {noisy_text}"

        # Po wybraniu języka używamy tokenów specjalnych do oznaczenia kontekstu i niepewności w danych wejściowych
        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)

        clean_len_bytes = len(re.sub(r'<.*?>', '', noisy_text).encode('utf-8'))
        dynamic_max_tokens = min(256, max(24, clean_len_bytes * 2 + 16))

        # Zwracamy predykcję modelu, ograniczoną do dynamicznej liczby tokenów, z beam search i penalizacją powtórzeń
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=dynamic_max_tokens,
                num_beams=4,
                length_penalty=1.05,
                repetition_penalty=1.08,
                early_stopping=True
            )

        # Dekodujemy wynik i usuwamy znaczniki kontekstu oraz tokeny niepewności, aby uzyskać czysty tekst
        refined_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        refined_text = re.sub(r'<.*?>', '', refined_text).strip()

        # Przycinamy go do długości oczekiwanej w bajtach, aby uniknąć nadmiernego wydłużania tekstu przez model
        if len(self._correction_cache) > self.cache_size:
            self._correction_cache.clear()
        self._correction_cache[cache_key] = refined_text

        return refined_text
    
    def get_word_embeddings(self, texts):
        """ Zamienia listę słów na ich reprezentacje wektorowe w celu ułatwienia współpracy między modelami. """
        if self.model is None or self.tokenizer is None:
            # Fallback, jeśli model nie jest załadowany
            return torch.zeros((len(texts), 768)).to(self.device)

        # Tokenizacja
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        # Forward pass
        with torch.no_grad():
            if hasattr(self.model, 'encoder'):
                outputs = self.model.encoder(**encoded)
            else:
                outputs = self.model(**encoded)

            # Pobieramy ostatni stan ukryty
            last_hidden_state = outputs.last_hidden_state

            # Uśredniamy wektory liter, ignorując padding
            attention_mask = encoded['attention_mask']
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()

            # Sumujemy wektory i dzielimy przez liczbę faktycznych tokenów
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

            # Wynikowy wektor (embedding słowa)
            word_embeddings = sum_embeddings / sum_mask

        return word_embeddings

    def score_text(
        self,
        text: str,
        context: str = "",
        lang: str = "en",
        noisy_input: str | None = None,
    ) -> float:
        """ Oblicza znormalizowany względem długości log-likelihood kandydata (im bliżej 0.0, tym wyższe prawdopodobieństwo).
            Gdy podano `noisy_input`, ocenia P(text | context, noisy_input); w przeciwnym razie maskuje wejście OCR
            tokenem `<extra_id_0>`, eliminując efekt bezrefleksyjnego kopiowania wejścia przez enkoder ByT5. """
        if self.model is None or self.tokenizer is None:
            return 0.0

        candidate = (text or "").strip()
        if not candidate:
            return float("-inf")

        is_pl = str(lang).lower().startswith("pl") or "<pl>" in (context or "")
        lang_tag = "<pl>" if is_pl else "<en>"
        clean_ctx = re.sub(r"<(pl|en)>", "", context or "").strip()
        ctx_str = f"{lang_tag} {clean_ctx}".strip()

        src_payload = noisy_input.strip() if (noisy_input and noisy_input.strip()) else "<extra_id_0>"
        if is_pl:
            prompt = f"kontekst: {ctx_str} popraw ocr: {src_payload}"
        else:
            prompt = f"context: {ctx_str} fix ocr: {src_payload}"

        self.model.eval()
        with torch.inference_mode():
            enc = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)

            labels = self.tokenizer(
                text_target=candidate,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            ).input_ids.to(self.device)

            if self.tokenizer.pad_token_id is not None:
                labels = labels.masked_fill(labels == self.tokenizer.pad_token_id, -100)

            outputs = self.model(**enc, labels=labels)
            return -float(outputs.loss.item())
        
    def predict_page_batched(self, lines_list):
        """ Przetwarza całą stronę (listę linii) sekwencyjnie. Poprzednia poprawiona linia staje się kontekstem dla następnej. """
        refined_page = []
        prev_context = ""

        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Start korekty semantycznej strony ({len(lines_list)} linii).")

        for line in lines_list:
            # Korekta obecnej linii przy użyciu kontekstu poprzedniej
            refined_line = self.refine(line, prefix_context=prev_context)
            refined_page.append(refined_line)

            # Aktualizacja kontekstu dla następnego kroku
            prev_context = refined_line

        return refined_page


class DubiousRegionSelector:
    """ Moduł selekcji regionów niepewnych. Identyfikuje fragmenty słowa, które wymagają weryfikacji przez CapsNet.
        Ignoruje interpunkcję (zostawiając ją CRNN i Transformerowi) oraz identyfikuje ryzykowne znaki pod kątem
        polskich diakrytyków."""
    def __init__(self, char_list: list[str], split_risky_chars: list[str]):
        self.char_list = char_list
        self.split_risky_chars = split_risky_chars

        # Fallback używany wyłącznie wtedy, gdy plik macierzy pomyłek jeszcze nie istnieje
        self.fallback_risky_chars = {"a", "c", "e", "l", "n", "o", "s", "z", "x"}
        self.punctuation_marks = {".", ",", "!", "?", ":", ";", "-", "'", '"', "(", ")"}

        # Cache dla macierzy pomyłek: (high_risk_fp_indices, confusing_fn_indices)
        self._cached_risk_sets = None
        self._last_matrix_path = None
        self._last_matrix_mtime = None

    def _get_confusion_risk_sets(self, path_str: str) -> tuple[set[int], set[int]]:
        """ Wyznacza z macierzy pomyłek dwa zbiory indeksów (w przestrzeni char_list):
            1. high_risk (błędy kolumnowe / FP): znaki, które CRNN często podstawia zamiast innych (np. 'a' za 'ą').
            2. medium_risk (błędy wierszowe / FN): znaki, które CRNN najczęściej gubi lub myli. """
        if not path_str:
            return set(), set()

        path = Path(path_str)

        try:
            if not path.is_file():
                return set(), set()

            current_mtime = path.stat().st_mtime
            if (
                path == self._last_matrix_path
                and current_mtime == self._last_matrix_mtime
                and self._cached_risk_sets is not None
            ):
                return self._cached_risk_sets

            cm_data = np.load(path, allow_pickle=False)

            if hasattr(cm_data, "close"):
                cm_data.close()
                tqdm.write(f"[{now()}] Warning: Plik {path.name} jest archiwum .npz zamiast macierzy .npy.")
                return set(), set()

            if (
                not isinstance(cm_data, np.ndarray)
                or cm_data.ndim != 2
                or cm_data.size == 0
                or cm_data.shape[0] != cm_data.shape[1]
            ):
                tqdm.write(
                    f"[{now()}] Warning: Macierz w {path.name} ma nieprawidłowy kształt "
                    f"(shape={getattr(cm_data, 'shape', 'N/A')})."
                )
                return set(), set()

            cm = cm_data.astype(np.float64, copy=False)

            # Jeśli macierz CRNN zawiera klasę [blank] na indeksie 0, odcinamy ją, aby wyrównać indeksy do char_list
            if cm.shape[0] == len(self.char_list) + 1:
                cm = cm[1:, 1:]

            diag = np.diag(cm)
            # Błędy kolumnowe (FP): ile razy model przewidział dany znak błędnie zamiast innego
            fp_scores = np.nan_to_num(cm.sum(axis=0) - diag, nan=0.0, posinf=0.0, neginf=0.0)

            # Błędy wierszowe (FN): ile razy prawdziwy znak został pomylony z innym
            fn_scores = np.nan_to_num(cm.sum(axis=1) - diag, nan=0.0, posinf=0.0, neginf=0.0)

            # Wyznaczamy indeksy znaków, które są w najwyższym ryzyku błędów FP i FN
            fp_nonzero = np.flatnonzero(fp_scores > 0)
            high_risk = (
                set(fp_nonzero[np.argsort(fp_scores[fp_nonzero])[-10:]].tolist())
                if fp_nonzero.size > 0
                else set()
            )

            # Poza tym, wyznaczamy indeksy znaków, które są w najwyższym ryzyku błędów FN (gubienie lub mylenie)
            fn_nonzero = np.flatnonzero(fn_scores > 0)
            medium_risk = (
                # 15 najczęściej gubionych znaków, znowu liczba wyznaczona eksperymentalnie, bo nie było danych do optymalizacji
                set(fn_nonzero[np.argsort(fn_scores[fn_nonzero])[-15:]].tolist())
                if fn_nonzero.size > 0
                else set()
            )

            # W ten sposób mamy kompletne zbiory ryzykownych znaków do dalszej analizy w selektorze regionów niepewnych
            self._cached_risk_sets = (high_risk, medium_risk)
            self._last_matrix_path = path
            self._last_matrix_mtime = current_mtime

            return self._cached_risk_sets

        # Obsługa błędów przy wczytywaniu macierzy pomyłek, po return, bo nie chcemy przerywać działania programu, tylko logować problem
        except (OSError, ValueError, TypeError, EOFError) as e:
            tqdm.write(f"[{now()}] Błąd krytyczny macierzy pomyłek ({path.name}): {e}")
            return set(), set()
        
        
    def select_dubious_groups(
        self,
        crnn_probs: torch.Tensor,
        width: int,
        confusion_matrix_path: str = "",
        intensive: bool = False,
        merge: bool = True,
    ) -> list:
        """ Wybiera grupy kroków czasowych, które są niepewne i wymagają weryfikacji przez CapsNet.
            Zwraca listę słowników z informacjami o wycinkach (x1, x2) i prawdopodobieństwie. """
        steps = crnn_probs.shape[0]
        if steps == 0:
            return []

        # Sprawdzamy, czy tensor prawdopodobieństw jest już w formacie softmax, żeby nie robić ponownego obliczania softmaxu
        is_already_probs = (
            crnn_probs.min() >= 0.0
            and crnn_probs.max() <= 1.0
            and torch.allclose(
                crnn_probs.sum(dim=-1),
                torch.ones(steps, device=crnn_probs.device, dtype=crnn_probs.dtype),
                atol=1e-2,
            )
        )

        # Obliczamy prawdopodobieństwa i marginesy dla każdego kroku czasowego
        probs = crnn_probs if is_already_probs else torch.softmax(crnn_probs, dim=-1)
        top_p, top_idx = torch.topk(probs, min(2, probs.shape[-1]), dim=-1)
        top1_p, top1_idx = top_p[:, 0], top_idx[:, 0]
        margin = (top1_p - top_p[:, 1]) if top_p.shape[-1] > 1 else top1_p

        # Wyznaczamy okno czasowe dla CapsNetu, jako proporcję szerokości obrazu do liczby kroków czasowych, z dodatkowym marginesem
        stride = width / steps
        window_factor = 3.5 if intensive else 2.8
        half_window = int((stride * window_factor) / 2)

        # Pobieramy indeksy znaków, które są często mylone z innymi
        high_risk_indices, medium_risk_indices = self._get_confusion_risk_sets(confusion_matrix_path)
        risky_chars = (
            {c.lower() for c in self.split_risky_chars}
            if self.split_risky_chars
            else self.fallback_risky_chars
        )
        has_blank_offset = probs.shape[-1] == len(self.char_list) + 1

        # Tworzymy listę kandydatów do weryfikacji przez CapsNet
        candidates = []
        base_threshold = 0.60 if intensive else 0.50
        substitution_threshold = 0.75
        polish_risk_threshold = 0.85
        margin_min = 0.18

        capsnet_targets = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")

        # Dla każdego kroku czasowego sprawdzamy, czy spełnia kryteria niepewności, i ewentualnie dodajemy go do listy kandydatów
        for t in range(steps):
            char_idx = int(top1_idx[t].item())
            
            # Pomijamy pustą klatkę CTC [blank]
            if has_blank_offset and char_idx == 0:
                continue

            list_idx = char_idx - 1 if has_blank_offset else char_idx
            char_str = self.char_list[list_idx] if 0 <= list_idx < len(self.char_list) else ""

            # Pomijamy znaki interpunkcyjne i znaki, które nie są obsługiwane przez CapsNet
            if char_str in self.punctuation_marks or char_str not in capsnet_targets:
                continue

            current_limit = base_threshold
            if char_str.lower() in risky_chars or list_idx in high_risk_indices:
                current_limit = polish_risk_threshold
            elif list_idx in medium_risk_indices:
                current_limit = substitution_threshold

            if top1_p[t] < current_limit or margin[t] < margin_min:
                center_x = int((t + 0.5) * stride)
                candidates.append({
                    'timestep': t,
                    'x1': max(0, center_x - half_window),
                    'x2': min(width, center_x + half_window),
                    'prob': top1_p[t].item(),
                    'char': char_str
                })

        if not candidates:
            return []

        # Grupujemy sąsiadujące kroki czasowe w spójne wycinki dla CapsNetu
        final_groups = []
        current_group = [candidates[0]]

        """ Wyznacza niepewne fragmenty predykcji CRNN i grupuje je w przedziały do weryfikacji przez CapsNet.
            Metoda analizuje rozkład prawdopodobieństw w kolejnych krokach czasowych CTC:
            1. Pomija puste klatki, znaki interpunkcyjne oraz znaki spoza docelowego alfabetu.
            2. Kwalifikuje klatki jako niepewne, gdy pewność top-1 spada poniżej progu adaptacyjnego
                (podwyższanego dla polskich znaków wysokiego ryzyka oraz klas z największą liczbą błędów
                w macierzy pomyłek) lub gdy różnica między top-1 a top-2 jest mniejsza niż `0.18`, wyznaczone
                na sztywno, bo nie ma możliwości użycia wartości dynamicznych, ze względu na zbyt mały rozmiar danych.
            3. Scala sąsiednie niepewne klatki odległe o maksymalnie 3 kroki czasowe w pojedyncze grupy,
                aby pojedyncza, szersza litera była analizowana przez CapsNet tylko raz. Zakładamy tutaj,
                że jeśli kilka kroków czasowych jest niepewnych, to prawdopodobnie dotyczą tego samego znaku."""
        for i in range(1, len(candidates)):
            if candidates[i]['timestep'] - current_group[-1]['timestep'] <= 3:
                current_group.append(candidates[i])
            else:
                final_groups.append(self._merge_group(current_group) if merge else current_group)
                current_group = [candidates[i]]

        final_groups.append(self._merge_group(current_group) if merge else current_group)
        return final_groups

    @staticmethod
    def _merge_group(group: list[dict]) -> dict:
        """ Łączy kilka kroków czasowych w jeden spójny wycinek dla CapsNetu. """
        return {
            'timestep': group[len(group) // 2]['timestep'],
            'x1': min(c['x1'] for c in group),
            'x2': max(c['x2'] for c in group)
        }


class FinalInferenceEngine:
    """ Pełny proces kaskadowy: CRNN -> CapsNet -> Transformer z Trybem Paniki i Early Drop. """
    def __init__(self, crnn_pipe, transformer_refiner):
        self.vision = crnn_pipe  # CRNNInferencePipeline połączony z CascadeRefinementNetwork
        self.semantic = transformer_refiner  # TransformerRefiner
        
        # Statystyki z normalizacji IAM do odwracania transformacji przy filtrach
        self.iam_mean = 0.8491
        self.iam_std = 0.2259

    def _calculate_crnn_confidence(self, log_probs):
        """ Oblicza pewność słowa opartą o Power Mean (silniej karze klatki niepewne). """
        probs = torch.softmax(log_probs, dim=-1).squeeze(1)
        max_probs, top_idx = torch.max(probs, dim=-1)
        valid_probs = max_probs[top_idx != 0] # Ignorujemy blanki
        
        if len(valid_probs) == 0: return 0.0
        return float(torch.sum(valid_probs ** 2) / torch.sum(valid_probs))

    def _run_crnn_pass(self, img_tensor):
        """ Uruchamia pojedynczy przebieg CRNN i zwraca komplet danych (wraz z 1024-wymiarowym kontekstem BiLSTM). """
        with torch.no_grad():
            raw_logits, context_maps = self.vision.model(img_tensor.to(DEVICE), return_full_context=True)
            crnn_text = self.vision.encoder.decode_greedy(raw_logits)[0][0]
            log_probs = raw_logits.log_softmax(2)
            conf = self._calculate_crnn_confidence(log_probs)
        return crnn_text, log_probs, context_maps, conf

    def _apply_clahe(self, img_tensor):
        """ Adaptacyjne wyrównywanie histogramu - ratuje kontrast. """
        img_np = img_tensor.squeeze().cpu().numpy()
        img_unnorm = np.clip((img_np * self.iam_std) + self.iam_mean, 0, 1)
        img_uint8 = (img_unnorm * 255).astype(np.uint8)
        
        clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
        img_clahe = clahe.apply(img_uint8)
        
        img_norm = ((img_clahe.astype(np.float32) / 255.0) - self.iam_mean) / self.iam_std
        return torch.tensor(img_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    def _run_tta_pass(self, img_tensor):
        """ Deterministyczne TTA jasności w zakresie fizycznym z zachowaniem kontekstu 1024D. """
        self.vision.model.eval()
        predictions = []
        min_norm = (0.0 - self.iam_mean) / self.iam_std
        max_norm = (1.0 - self.iam_mean) / self.iam_std

        with torch.no_grad():
            base_image = img_tensor.to(DEVICE)
            _, base_context = self.vision.model(base_image, return_full_context=True)

            for delta in (-0.08, 0.0, 0.08):
                aug_image = base_image if delta == 0.0 else torch.clamp(
                    base_image + (delta / self.iam_std), min=min_norm, max=max_norm
                )
                logits, _ = self.vision.model(aug_image, return_full_context=True)
                predictions.append(torch.softmax(logits.float(), dim=-1))

        avg_probs = torch.stack(predictions).mean(dim=0).clamp(min=1e-8)
        avg_probs = avg_probs / avg_probs.sum(dim=-1, keepdim=True)
        avg_log_probs = torch.log(avg_probs)

        crnn_text = self.vision.encoder.decode_greedy(avg_log_probs)[0][0]
        conf = self._calculate_crnn_confidence(avg_log_probs)
        return crnn_text, avg_log_probs, base_context, conf

    def _decode_with_char_alignment(self, log_probs_2d: torch.Tensor, step_unc_mask: list[int]):
        """ Dekoduje CTC greedy i rzutuje maskę niepewności klatek czasowych [T] na konkretne znaki słowa [L]. """
        preds = torch.argmax(log_probs_2d, dim=-1).cpu().tolist()
        idx_to_char = getattr(
            self.vision.encoder, "num_to_char",
            getattr(self.vision.encoder, "idx_to_char", {})
        )

        chars = []
        char_unc_mask = []
        prev_idx = 0

        for t, idx in enumerate(preds):
            if idx != 0 and idx != prev_idx:
                ch = idx_to_char.get(idx, "")
                if ch:
                    chars.append(ch)
                    is_unc = 1 if (t < len(step_unc_mask) and step_unc_mask[t] > 0) else 0
                    char_unc_mask.append(is_unc)
            elif idx == prev_idx and idx != 0 and char_unc_mask:
                if t < len(step_unc_mask) and step_unc_mask[t] > 0:
                    char_unc_mask[-1] = 1
            prev_idx = idx

        return "".join(chars), char_unc_mask

    def _measure_ink_ratio(self, img_tensor):
        """ Zwraca udział pikseli atramentu [0.0 - 1.0] niezależnie od skali tensora. """
        arr = img_tensor.detach().cpu().float().numpy()
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3:
            arr = arr.mean(axis=0)

        arr_min, arr_max = float(arr.min()), float(arr.max())
        if arr_max - arr_min < 1e-6:
            return 0.0

        gray = ((arr - arr_min) / (arr_max - arr_min) * 255.0).astype(np.uint8)
        _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

        # Zakładamy, że tło dominuje na brzegach obrazu
        border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
        bg_is_white = np.median(border) > 127
        ink_mask = (binary == 0) if bg_is_white else (binary == 255)
        return float(np.mean(ink_mask))


    def _apply_ink_aware_morphology(self, img_tensor, ink_ratio):
        """ Dobiera kierunek morfologii do gęstości atramentu: rozkleja nadmiar lub pogrubia braki. """
        device = img_tensor.device
        dtype = img_tensor.dtype
        arr = img_tensor.detach().cpu().float().numpy()
        squeeze_batch = False
        if arr.ndim == 4:
            arr = arr[0]
            squeeze_batch = True

        c, h, w = arr.shape
        arr_min, arr_max = float(arr.min()), float(arr.max())
        if arr_max - arr_min < 1e-6:
            return img_tensor

        gray = ((arr[0] - arr_min) / (arr_max - arr_min) * 255.0).astype(np.uint8)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        bg_is_white = np.median(border) > 127

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2, 2))

        if ink_ratio > 0.34:
            # Za dużo atramentu (rozlany tusz / sklejone znaki) -> ścieńczenie atramentu
            processed = cv.dilate(gray, kernel, iterations=1) if bg_is_white else cv.erode(gray, kernel, iterations=1)
        elif ink_ratio < 0.10:
            # Za mało atramentu (wyblakły tusz) -> pogrubienie atramentu
            processed = cv.erode(gray, kernel, iterations=1) if bg_is_white else cv.dilate(gray, kernel, iterations=1)
        else:
            # Normalna gęstość -> delikatne otwarcie usuwające drobny szum bez sklejania
            processed = cv.morphologyEx(gray, cv.MORPH_CLOSE if bg_is_white else cv.MORPH_OPEN, kernel)

        norm = processed.astype(np.float32) / 255.0 * (arr_max - arr_min) + arr_min
        out = np.repeat(norm[None, :, :], c, axis=0)
        if squeeze_batch:
            out = out[None, :, :, :]
        return torch.from_numpy(out).to(device=device, dtype=dtype)


    def _compute_dynamic_thresholds(self, log_probs, ink_ratio):
        """ Wyznacza adaptacyjny próg paniki oraz najniższą pewność pojedynczego znaku. """
        base_panic = getattr(self, "base_panic_threshold", 0.50)
        early_drop = getattr(self, "early_drop_threshold", 0.15)

        probs = torch.softmax(log_probs.squeeze(1), dim=-1)  # [T, C]
        max_probs, pred_ids = probs.max(dim=-1)

        # Pomijamy klatki blank (indeks 0), aby ocenić pewność samych znaków
        non_blank_mask = pred_ids != 0
        if non_blank_mask.any():
            char_probs = max_probs[non_blank_mask]
            min_char_conf = float(char_probs.min().item())
            est_len = int(non_blank_mask.sum().item())
        else:
            min_char_conf = 0.0
            est_len = 0

        # Dłuższe wyrazy mają nieco niższy próg średni, ale ekstremalny ink_ratio podnosi czujność
        len_offset = -0.07 * min(est_len / 12.0, 1.0)
        ink_offset = 0.06 if (ink_ratio > 0.36 or ink_ratio < 0.08) else 0.0

        dynamic_panic = float(np.clip(base_panic + len_offset + ink_offset, 0.38, 0.65))
        return dynamic_panic, early_drop, min_char_conf


    def _apply_semantic_veto(self, caps_text, semantic_proposal, char_unc_mask, caps_conf, semantic_conf, hybrid_conf):
        """ Rozstrzyga konflikt między CapsNet a ByT5 na podstawie budżetu niepewnych znaków, żeby uniknąć halucynacji. """
        proposal = (semantic_proposal or "").strip()

        # Pusta odpowiedź lub brak zmian ze strony Transformera, to akceptacja CapsNet
        if not proposal:
            return caps_text, True
        if proposal == caps_text:
            return caps_text, False

        dist = Levenshtein.distance(caps_text, proposal)
        len_diff = abs(len(caps_text) - len(proposal))
        unc_count = sum(1 for m in char_unc_mask if m > 0)

        # CapsNet jest pewny i nie zgłosił żadnych niepewnych znaków
        if caps_conf > 0.95 and unc_count == 0:
            return caps_text, True

        # Ochrona przed halucynacją długości: jeśli różnica długości jest większa niż liczba niepewnych znaków + 1, odrzucamy propozycję
        max_allowed_len_diff = max(2, unc_count + 1)
        if len_diff > max_allowed_len_diff:
            return caps_text, True

        # ByT5 może zmienić tyle znaków, ile było w <unc> (+1 marginesu tylko przy słabej wizji)
        extra_tolerance = 1 if caps_conf < 0.65 else 0
        allowed_edits = max(1, unc_count) + extra_tolerance
        if dist > allowed_edits and caps_conf >= 0.60:
            return caps_text, True

        # Wybieramy źródło o wyższej pewności, jeśli oba niewystarczająco pewne
        if semantic_conf + 0.25 < caps_conf and caps_conf > 0.70:
            return caps_text, True
        if hybrid_conf < 0.35 and caps_conf >= semantic_conf:
            return caps_text, True

        return proposal, False


    def process_word(self, img_crnn, img_caps, prev_context="", left_context=""):
        self.vision.model.eval()

        # Standardowa predykcja CRNN + analiza gęstości atramentu i progów adaptacyjnych
        crnn_text, log_probs, context_maps, crnn_conf = self._run_crnn_pass(img_crnn)
        ink_ratio = self._measure_ink_ratio(img_crnn)
        panic_threshold, early_drop_threshold, min_char_conf = self._compute_dynamic_thresholds(log_probs, ink_ratio)

        needs_rescue = (crnn_conf < panic_threshold) or (min_char_conf < 0.32 and len(crnn_text) > 1)

        if needs_rescue:
            img_clahe = self._apply_clahe(img_crnn)
            c_text, c_log_probs, c_ctx, c_conf = self._run_crnn_pass(img_clahe)
            if c_conf > crnn_conf:
                crnn_text, log_probs, context_maps, crnn_conf = c_text, c_log_probs, c_ctx, c_conf
                img_crnn = img_clahe
                ink_ratio = self._measure_ink_ratio(img_crnn)

            if crnn_conf < panic_threshold:
                img_morph = self._apply_ink_aware_morphology(img_crnn, ink_ratio)
                m_text, m_log_probs, m_ctx, m_conf = self._run_crnn_pass(img_morph)
                if m_conf > crnn_conf:
                    crnn_text, log_probs, context_maps, crnn_conf = m_text, m_log_probs, m_ctx, m_conf
                    img_crnn = img_morph

            if crnn_conf < (panic_threshold - 0.05):
                t_text, t_log_probs, t_ctx, t_conf = self._run_tta_pass(img_crnn)
                if t_conf > crnn_conf:
                    crnn_text, log_probs, context_maps, crnn_conf = t_text, t_log_probs, t_ctx, t_conf

        if crnn_conf < early_drop_threshold:
            rejected_label = "[Nierozpoznano]"
            return {
                "crnn_result": crnn_text,
                "caps_result": "",
                "final_result": rejected_label,
                "is_semantic_rejected": True,
                "uncertain_zones": [1] * len(rejected_label),
                "caps_confidence": 0.0,
                "hybrid_confidence": 0.0,
                "dynamic_alpha": 0.0
            }

        # Wyodrębnienie pełnej sekwencji kontekstu BiLSTM [T, 1024] dla bieżącego słowa
        word_context_map = None
        if context_maps is not None:
            num_steps = log_probs.size(0)
            if context_maps.dim() == 3:
                if context_maps.size(1) == 1 and context_maps.size(0) == num_steps:
                    # Standardowy układ time-major [T, 1, 1024] -> [T, 1024]
                    word_context_map = context_maps.squeeze(1)
                elif context_maps.size(0) == 1 and context_maps.size(1) == num_steps:
                    # Alternatywny układ batch-first [1, T, 1024] -> [T, 1024]
                    word_context_map = context_maps.squeeze(0)
                elif context_maps.size(1) == 1:
                    word_context_map = context_maps.squeeze(1)
                else:
                    word_context_map = context_maps[0]
            elif context_maps.dim() == 2:
                word_context_map = context_maps

        # Ustalenie identyfikatora języka (0=PL, 1=EN) dla warstwy warunkowania kapsułek
        lang_code = str(getattr(self.semantic, "language", "en")).lower()
        lang_id = 0 if lang_code.startswith("pl") else 1

        # Poprawka CapsNet z pełną mapą kontekstu sekwencyjnego oraz lang_id
        probs_refined, step_unc_mask, caps_conf, debug_data = self.vision.refiner.refine_logits(
            log_probs.squeeze(1),
            img_caps.to(DEVICE),
            context_map=word_context_map,
            lang_id=lang_id,
        )

        caps_text, char_unc_mask = self._decode_with_char_alignment(probs_refined, step_unc_mask)
        if not caps_text:
            # Obejmujemy całą sekwencję jako niepewną, jeśli CapsNet nie zwrócił żadnego znaku
            caps_text = self.vision.encoder.decode_greedy(probs_refined.unsqueeze(1))[0][0]
            char_unc_mask = [0] * len(caps_text)

        meta_list = debug_data.get('batch_metadata') or (
            debug_data.get('metadata') if isinstance(debug_data.get('metadata'), list) else []
        )

        # Przygotowanie wejścia dla Transformera (na wyrównanej masce znaków)
        tagged_input = ""
        for char, m in zip(caps_text, char_unc_mask):
            if m > 0:
                tagged_input += f"<unc>{char}</unc>"
            else:
                tagged_input += char

        # Tworzymy kontekst dla korekty semantycznej, łącząc poprzednią linię i rozpoznane słowa po lewej stronie bieżącej linii
        combined_context = " ".join(
            part.strip() for part in (prev_context, left_context) if part and part.strip()
        )

        # Korekta Semantyczna ByT5 (uwzględnia poprzednią linię oraz rozpoznane słowa po lewej stronie bieżącej linii)
        semantic_proposal = self.semantic.refine(tagged_input, prefix_context=combined_context)
        semantic_score = self.semantic.score_text(
            semantic_proposal,
            context=combined_context,
            lang=getattr(self.semantic, "language", "en"),
            noisy_input=tagged_input,
        )
        semantic_conf = min(max(1.0 + (semantic_score / 20.0), 0.1), 1.0)

        # Dynamiczne wagowanie
        alpha = 0.6
        if len(caps_text) > 7:
            alpha -= 0.15
        elif len(caps_text) <= 3:
            alpha += 0.15

        if caps_conf > 0.92:
            alpha += 0.1
        elif caps_conf < 0.6:
            alpha -= 0.2

        alpha = max(min(alpha, 0.9), 0.2)

        # Finalna fuzja i spójne Veto
        hybrid_conf = (alpha * caps_conf) + ((1.0 - alpha) * semantic_conf)
        final_text, is_rejected = self._apply_semantic_veto(
            caps_text=caps_text,
            semantic_proposal=semantic_proposal,
            char_unc_mask=char_unc_mask,
            caps_conf=caps_conf,
            semantic_conf=semantic_conf,
            hybrid_conf=hybrid_conf
        )

        return {
            "crnn_result": crnn_text,
            "caps_result": tagged_input,
            "final_result": final_text,
            "is_semantic_rejected": is_rejected,
            "uncertain_zones": char_unc_mask,
            "caps_confidence": round(caps_conf, 3),
            "hybrid_confidence": round(float(hybrid_conf), 3),
            "dynamic_alpha": round(alpha, 2)
        }

    def process_line(self, word_crops: list, prev_line_context: str = "") -> dict:
        """ Przetwarza sekwencję wycinków słów w obrębie jednej linii:
            1. Wykonuje etap wizyjny (CRNN + Tryb Paniki + CapsNet) dla każdego słowa.
            2. Składa pełną linię z tagami <unc> i uruchamia ByT5 jednokrotnie dla całej linii
               (z zachowaniem kontekstu poprzedniej linii oraz dwukierunkowego kontekstu zdania).
            3. Wyrównuje wynik ByT5 do poszczególnych wycinków słów i stosuje lokalne Semantic Veto. """
        if not word_crops:
            return {"line_text": "", "words": []}

        self.vision.model.eval()
        word_results = [None] * len(word_crops)
        active_entries = []

        lang_code = str(getattr(self.semantic, "language", "en")).lower()
        lang_id = 0 if lang_code.startswith("pl") else 1

        # Etap 1 i 2: Analiza wizyjna CRNN + CapsNet dla każdego wycinka słowa w linii
        for idx, item in enumerate(word_crops):
            if isinstance(item, dict):
                img_crnn = item["img_crnn"]
                img_caps = item["img_caps"]
            else:
                img_crnn, img_caps = item[0], item[1]

            crnn_text, log_probs, context_maps, crnn_conf = self._run_crnn_pass(img_crnn)
            ink_ratio = self._measure_ink_ratio(img_crnn)
            panic_threshold, early_drop_threshold, min_char_conf = self._compute_dynamic_thresholds(
                log_probs, ink_ratio
            )

            needs_rescue = (crnn_conf < panic_threshold) or (min_char_conf < 0.32 and len(crnn_text) > 1)
            if needs_rescue:
                img_clahe = self._apply_clahe(img_crnn)
                c_text, c_log_probs, c_ctx, c_conf = self._run_crnn_pass(img_clahe)
                if c_conf > crnn_conf:
                    crnn_text, log_probs, context_maps, crnn_conf = c_text, c_log_probs, c_ctx, c_conf
                    img_crnn = img_clahe
                    ink_ratio = self._measure_ink_ratio(img_crnn)

                if crnn_conf < panic_threshold:
                    img_morph = self._apply_ink_aware_morphology(img_crnn, ink_ratio)
                    m_text, m_log_probs, m_ctx, m_conf = self._run_crnn_pass(img_morph)
                    if m_conf > crnn_conf:
                        crnn_text, log_probs, context_maps, crnn_conf = m_text, m_log_probs, m_ctx, m_conf
                        img_crnn = img_morph

                if crnn_conf < (panic_threshold - 0.05):
                    t_text, t_log_probs, t_ctx, t_conf = self._run_tta_pass(img_crnn)
                    if t_conf > crnn_conf:
                        crnn_text, log_probs, context_maps, crnn_conf = t_text, t_log_probs, t_ctx, t_conf

            if crnn_conf < early_drop_threshold:
                rejected_label = "[Nierozpoznano]"
                word_results[idx] = {
                    "crnn_result": crnn_text,
                    "caps_result": "",
                    "final_result": rejected_label,
                    "is_semantic_rejected": True,
                    "uncertain_zones": [1] * len(rejected_label),
                    "caps_confidence": 0.0,
                    "hybrid_confidence": 0.0,
                    "dynamic_alpha": 0.0,
                }
                continue

            word_context_map = None
            if context_maps is not None:
                num_steps = log_probs.size(0)
                if context_maps.dim() == 3:
                    if context_maps.size(1) == 1 and context_maps.size(0) == num_steps:
                        word_context_map = context_maps.squeeze(1)
                    elif context_maps.size(0) == 1 and context_maps.size(1) == num_steps:
                        word_context_map = context_maps.squeeze(0)
                    elif context_maps.size(1) == 1:
                        word_context_map = context_maps.squeeze(1)
                    else:
                        word_context_map = context_maps[0]
                elif context_maps.dim() == 2:
                    word_context_map = context_maps

            probs_refined, step_unc_mask, caps_conf, _ = self.vision.refiner.refine_logits(
                log_probs.squeeze(1),
                img_caps.to(DEVICE),
                context_map=word_context_map,
                lang_id=lang_id,
            )

            caps_text, char_unc_mask = self._decode_with_char_alignment(probs_refined, step_unc_mask)
            if not caps_text:
                caps_text = self.vision.encoder.decode_greedy(probs_refined.unsqueeze(1))[0][0]
                char_unc_mask = [0] * len(caps_text)

            tagged_word = "".join(
                f"<unc>{ch}</unc>" if m > 0 else ch
                for ch, m in zip(caps_text, char_unc_mask)
            )

            active_entries.append({
                "slot_idx": idx,
                "crnn_text": crnn_text,
                "caps_text": caps_text,
                "tagged_word": tagged_word,
                "char_unc_mask": char_unc_mask,
                "caps_conf": float(caps_conf),
            })

        # Etap 3: Pojedyncza korekta liniowa ByT5 z dwukierunkowym kontekstem całej linii
        if active_entries:
            line_ctx = (prev_line_context or "").strip()
            caps_words = [e["caps_text"] for e in active_entries]
            tagged_line = " ".join(e["tagged_word"] for e in active_entries)

            has_uncertain_word = any(
                any(m > 0 for m in e["char_unc_mask"]) or e["caps_conf"] <= 0.95
                for e in active_entries
            )

            if has_uncertain_word and tagged_line.strip():
                refined_line = self.semantic.refine(tagged_line, prefix_context=line_ctx)
                semantic_score = self.semantic.score_text(
                    refined_line,
                    context=line_ctx,
                    lang=getattr(self.semantic, "language", "en"),
                    noisy_input=tagged_line,
                )
                line_semantic_conf = min(max(1.0 + (semantic_score / 20.0), 0.1), 1.0)
            else:
                refined_line = " ".join(caps_words)
                line_semantic_conf = 1.0

            # Wyrównanie wyrazów z poprawionej linii do wycinków wejściowych (z obsługą sklejeń i rozbić)
            n_active = len(active_entries)
            proposals = list(caps_words)
            merge_spans = {}
            merged_into_prev = set()

            refined_words = refined_line.split()
            if refined_words:
                matcher = difflib.SequenceMatcher(None, caps_words, refined_words)
                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag == "equal":
                        for d in range(i2 - i1):
                            proposals[i1 + d] = refined_words[j1 + d]
                    elif tag == "replace":
                        span_c = i2 - i1
                        span_r = j2 - j1
                        if span_c == span_r:
                            for d in range(span_c):
                                proposals[i1 + d] = refined_words[j1 + d]
                        elif span_c == 1 and span_r > 1:
                            proposals[i1] = " ".join(refined_words[j1:j2])
                        elif span_c > 1 and span_r == 1:
                            proposals[i1] = refined_words[j1]
                            merge_spans[i1] = (i1, i2)
                            for k in range(i1 + 1, i2):
                                proposals[k] = ""
                                merged_into_prev.add(k)
                        else:
                            common = min(span_c, span_r)
                            for d in range(common):
                                proposals[i1 + d] = refined_words[j1 + d]
                            if span_r > span_c:
                                proposals[i2 - 1] = f"{proposals[i2 - 1]} {' '.join(refined_words[j1 + common:j2])}".strip()
                            else:
                                merge_spans[i1 + common - 1] = (i1 + common - 1, i2)
                                for k in range(i1 + common, i2):
                                    proposals[k] = ""
                                    merged_into_prev.add(k)
                    elif tag == "delete":
                        for k in range(i1, i2):
                            proposals[k] = ""
                    elif tag == "insert":
                        target_k = min(n_active - 1, max(0, i1 - 1))
                        proposals[target_k] = f"{proposals[target_k]} {' '.join(refined_words[j1:j2])}".strip()

            # Etap 4: Granularne Semantic Veto oraz zapis wyników dla każdego wycinka
            accepted_merge_anchors = set()
            for k, entry in enumerate(active_entries):
                caps_text = entry["caps_text"]
                char_unc_mask = entry["char_unc_mask"]
                caps_conf = entry["caps_conf"]

                alpha = 0.6
                if len(caps_text) > 7:
                    alpha -= 0.15
                elif len(caps_text) <= 3:
                    alpha += 0.15

                if caps_conf > 0.92:
                    alpha += 0.1
                elif caps_conf < 0.6:
                    alpha -= 0.2

                alpha = max(min(alpha, 0.9), 0.2)
                hybrid_conf = (alpha * caps_conf) + ((1.0 - alpha) * line_semantic_conf)

                if k in merged_into_prev:
                    anchor_accepted = any(
                        a in accepted_merge_anchors and a <= k < end_idx
                        for a, (_, end_idx) in merge_spans.items()
                    )
                    if anchor_accepted:
                        final_text, is_rejected = "", False
                    else:
                        final_text, is_rejected = caps_text, True
                elif k in merge_spans:
                    s_start, s_end = merge_spans[k]
                    span_caps = " ".join(active_entries[m]["caps_text"] for m in range(s_start, s_end))
                    span_mask = []
                    for m in range(s_start, s_end):
                        if span_mask:
                            span_mask.append(0)
                        span_mask.extend(active_entries[m]["char_unc_mask"])
                    span_conf = min(active_entries[m]["caps_conf"] for m in range(s_start, s_end))
                    span_hybrid = (alpha * span_conf) + ((1.0 - alpha) * line_semantic_conf)

                    merged_final, is_rejected = self._apply_semantic_veto(
                        caps_text=span_caps,
                        semantic_proposal=proposals[k],
                        char_unc_mask=span_mask,
                        caps_conf=span_conf,
                        semantic_conf=line_semantic_conf,
                        hybrid_conf=span_hybrid,
                    )
                    if not is_rejected:
                        final_text = merged_final
                        accepted_merge_anchors.add(k)
                    else:
                        final_text = caps_text
                else:
                    final_text, is_rejected = self._apply_semantic_veto(
                        caps_text=caps_text,
                        semantic_proposal=proposals[k],
                        char_unc_mask=char_unc_mask,
                        caps_conf=caps_conf,
                        semantic_conf=line_semantic_conf,
                        hybrid_conf=hybrid_conf,
                    )

                word_results[entry["slot_idx"]] = {
                    "crnn_result": entry["crnn_text"],
                    "caps_result": entry["tagged_word"],
                    "final_result": final_text,
                    "is_semantic_rejected": is_rejected,
                    "uncertain_zones": char_unc_mask,
                    "caps_confidence": round(caps_conf, 3),
                    "hybrid_confidence": round(float(hybrid_conf), 3),
                    "dynamic_alpha": round(alpha, 2),
                }

        # Filtrujemy wyniki słów, aby uwzględnić tylko te, które mają sensowny wynik końcowy
        valid_word_results = [
            r for r in word_results
            if r is not None and str(r.get("final_result", "")).strip() not in ("", "[Nierozpoznano]")
        ]

        resolved_words = [str(r["final_result"]).strip() for r in valid_word_results]
        crnn_words = [str(r.get("crnn_result", "")).strip() for r in valid_word_results]
        caps_words = [
            str(r.get("caps_result", r.get("crnn_capsnet_result", ""))).strip()
            for r in valid_word_results
        ]

        """ Zbieranie niepewnych stref dla całej linii, aby umożliwić wizualizację i dalszą analizę. 
            Każda strefa niepewności jest przesunięta o odpowiednią liczbę znaków w linii,
            aby zachować spójność z finalnym wynikiem. """
        line_uncertain_zones = []
        char_offset = 0
        for r, w_final in zip(valid_word_results, resolved_words):
            zones = r.get("uncertain_zones") or []
            for char_idx, zone in enumerate(zones):
                if isinstance(zone, dict):
                    raw_pos = zone.get("pos", -1)
                    if isinstance(raw_pos, (int, float)) and not isinstance(raw_pos, bool) and int(raw_pos) >= 0:
                        pos = int(raw_pos)
                        if pos < len(w_final):
                            
                            shifted_zone = dict(zone)
                            shifted_zone["pos"] = char_offset + pos
                            line_uncertain_zones.append(shifted_zone)
                elif zone and char_idx < len(w_final):
                    line_uncertain_zones.append({"pos": char_offset + char_idx})
            char_offset += len(w_final) + 1

        # Finalne składanie wyników linii
        final_line = " ".join(resolved_words)
        crnn_line = " ".join(crnn_words)
        caps_line = " ".join(caps_words)

        confs = [
            float(r.get("hybrid_confidence", r.get("caps_confidence", 0.0)))
            for r in valid_word_results
        ]
        line_conf = (sum(confs) / len(confs)) if confs else 0.0
        used_semantic = (
            bool(active_entries)
            and bool(" ".join(e["tagged_word"] for e in active_entries).strip())
            and any(
                any(m > 0 for m in e["char_unc_mask"]) or e["caps_conf"] <= 0.95
                for e in active_entries
            )
        )

        return {
            "line_text": final_line,
            "crnn_result": crnn_line,
            "caps_result": caps_line,
            "final_result": final_line,
            "uncertain_zones": line_uncertain_zones,
            "confidence": round(line_conf, 3),
            "source": "line_beam_semantic" if used_semantic else "line_vision_only",
            "words": word_results,
        }

    
    def evaluate_cascade(self, word_samples: list) -> dict:
        """ Ewaluuje pełną kaskadę (CRNN -> CRNN+CapsNet -> CRNN+CapsNet+ByT5)
            i zwraca kompletne metryki CER, WER oraz Exact Match dla każdego etapu. """
        if not word_samples:
            return {
                "num_samples": 0,
                "crnn": {},
                "crnn_capsnet": {},
                "full_cascade": {},
                "veto_count": 0,
                "early_drop_count": 0,
                "predictions": [],
            }

        crnn_preds, caps_preds, final_preds, targets = [], [], [], []
        detailed_predictions = []
        veto_count = 0
        early_drop_count = 0
        running_context = ""

        for sample in tqdm(word_samples, desc="Ewaluacja kaskady HTR", leave=False):
            if isinstance(sample, dict):
                img_crnn = sample["img_crnn"]
                img_caps = sample["img_caps"]
                target = str(sample.get("target", "")).strip()
                has_explicit_ctx = "prev_context" in sample and sample["prev_context"] is not None
                prev_ctx = str(sample["prev_context"]) if has_explicit_ctx else running_context
            else:
                img_crnn, img_caps, target = sample[0], sample[1], str(sample[2]).strip()
                has_explicit_ctx = len(sample) > 3 and sample[3] is not None
                prev_ctx = str(sample[3]) if has_explicit_ctx else running_context

            res = self.process_word(img_crnn, img_caps, prev_context=prev_ctx)

            crnn_clean = re.sub(r'<.*?>', '', str(res.get("crnn_result", ""))).strip()
            caps_clean = re.sub(r'<.*?>', '', str(res.get("caps_result", ""))).strip()
            raw_final = str(res.get("final_result", "")).strip()

            if raw_final == "[Nierozpoznano]":
                early_drop_count += 1
                final_clean = ""
            else:
                final_clean = re.sub(r'<.*?>', '', raw_final).strip()

            if res.get("is_semantic_rejected", False):
                veto_count += 1

            crnn_preds.append(crnn_clean)
            caps_preds.append(caps_clean)
            final_preds.append(final_clean)
            targets.append(target)

            if not has_explicit_ctx and final_clean:
                running_context = f"{running_context} {final_clean}".strip()[-150:]

            detailed_predictions.append({
                "target": target,
                "crnn": crnn_clean,
                "crnn_capsnet": caps_clean,
                "final": final_clean,
                "is_semantic_rejected": bool(res.get("is_semantic_rejected", False)),
                "caps_confidence": res.get("caps_confidence", 0.0),
                "hybrid_confidence": res.get("hybrid_confidence", 0.0),
            })

        crnn_stats = _compute_cer_wer_stats(crnn_preds, targets)
        caps_stats = _compute_cer_wer_stats(caps_preds, targets)
        final_stats = _compute_cer_wer_stats(final_preds, targets)

        tqdm.write(
            f"[{now()}] WYNIKI KASKADY ({len(targets)} próbek) | "
            f"CRNN CER={crnn_stats['cer']:.4f} (WER={crnn_stats['wer']:.4f}) -> "
            f"CRNN+CapsNet CER={caps_stats['cer']:.4f} (WER={caps_stats['wer']:.4f}) -> "
            f"CRNN+CapsNet+ByT5 CER={final_stats['cer']:.4f} (WER={final_stats['wer']:.4f}) | "
            f"ExactMatch={final_stats['exact_match_pct']:.2f}% | Veto={veto_count}, EarlyDrop={early_drop_count}"
        )

        return {
            "num_samples": len(targets),
            "crnn": crnn_stats,
            "crnn_capsnet": caps_stats,
            "full_cascade": final_stats,
            "veto_count": veto_count,
            "early_drop_count": early_drop_count,
            "predictions": detailed_predictions,
        }
    

class HybridVisualErrorGenerator:
    """ Zaawansowany generator szumu symulujący błędy fizyczne i statystyczne HTR. """
    def __init__(self, matrix, char_list):
        self.char_list = char_list
        self.char_to_idx = {c: i for i, c in enumerate(char_list)}

        # Słownik złączeń i rozbić
        self.common_merges = {
            "rn": "m", "nn": "m", "ni": "m", "cl": "d",
            "ol": "d", "vv": "w", "ri": "n", "li": "u"
        }
        self.common_splits = {
            "m": "rn", "w": "vv", "d": "cl", "n": "ri", "u": "li"
        }

        # Degradacja polskich znaków diakrytycznych (częsty błąd CRNN przy braku ogonka/kreski)
        self.diacritic_strip = {
            "ą": "a", "ć": "c", "ę": "e", "ł": "l", "ń": "n",
            "ó": "o", "ś": "s", "ź": "z", "ż": "z",
            "Ą": "A", "Ć": "C", "Ę": "E", "Ł": "L", "Ń": "N",
            "Ó": "O", "Ś": "S", "Ź": "Z", "Ż": "Z",
        }

        # Przygotowanie prawdopodobieństw z macierzy pomyłek
        m = matrix.astype('float32')
        np.fill_diagonal(m, 0)
        sums = m.sum(axis=1, keepdims=True)
        self.probs = np.divide(m, sums, out=np.zeros_like(m), where=sums > 1e-6)


    def apply_errors(self, text, rate=0.15, use_markers=False):
        """ Generuje błędy z uwzględnieniem dryfu OCR, zniekształceń fizycznych i błędów segmentacji. """
        res = []
        i = 0
        while i < len(text):
            char = text[i]
            two_chars = text[i:i + 2]
            rand = random.random()

            # Jeśli to spacja, istnieje szansa, że Seam Carving jej nie zauważył (sklejenie słów)
            if char == " " and rand < (rate * 1.5): 
                i += 1
                continue

            # Symulacja utraty polskiego znaku diakrytycznego (wymusza rekonstrukcję ze słownika i kontekstu)
            if char in self.diacritic_strip and rand < max(0.35, rate * 2.0):
                stripped_c = self.diacritic_strip[char]
                if use_markers and random.random() < 0.65:
                    res.append(f"{UNC_START}{stripped_c}{UNC_END}")
                else:
                    res.append(stripped_c)
                i += 1
                continue

            # Symulacja dryfu - sąsiedni znak wpływa na obecny
            if 0 < i < len(text) - 1 and random.random() < 0.02:
                neighbor = text[i+1] if random.random() > 0.5 else text[i-1]
                char = random.choice([char, neighbor, char + neighbor])
                if len(char) > 1:
                    res.append(f"{UNC_START}{char}{UNC_END}" if use_markers else char)
                    i += 1
                    continue

            # Symulacja złączeń znaków
            if two_chars in self.common_merges and rand < 0.30:
                merged_c = self.common_merges[two_chars]
                if use_markers and random.random() < 0.5:
                    res.append(f"{UNC_START}{merged_c}{UNC_END}")
                else:
                    res.append(merged_c)
                i += 2
                continue

            # Symulacja rozbić znaku
            if char in self.common_splits and rand < 0.12:
                split_val = self.common_splits[char]
                if use_markers:
                    res.append("".join([f"{UNC_START}{c}{UNC_END}" for c in split_val]))
                else:
                    res.append(split_val)
                i += 1
                continue

            # Statystyczne błędy z Macierzy Pomyłek
            if rand < rate:
                src_idx = self.char_to_idx.get(char)
                if src_idx is not None and self.probs[src_idx].sum() > 0.5:
                    p_row = self.probs[src_idx]
                    p_row = p_row / p_row.sum()
                    new_c = np.random.choice(self.char_list, p=p_row)
                else:
                    new_c = random.choice(self.char_list) if random.random() < 0.15 else char

                if use_markers and random.random() < 0.7:
                    res.append(f"{UNC_START}{new_c}{UNC_END}")
                else:
                    res.append(new_c)
            else:
                # Prawidłowy znak
                if use_markers and random.random() < 0.03:
                    res.append(f"{UNC_START}{char}{UNC_END}")
                else:
                    res.append(char)

            # Sztuczne cięcie wewnątrz słowa (wstawienie fałszywej spacji po znaku) - nadsegmentacja
            if char != " " and random.random() < (rate * 0.5):
                res.append(" ")

            i += 1
        return "".join(res)


class ContextualCurriculumDataset(torch.utils.data.Dataset):
    """ Zbiór danych implementujący mechanizm przesuwnego okna: [Kontekst] + [Zaszumione wejście] -> [Oczyszczony cel] """
    def __init__(self, wiki_texts, real_pairs, generator, tokenizer):
        self.wiki_texts = wiki_texts  # Lista par (prev, curr) z Wiki
        self.real_pairs = real_pairs  # Lista słowników {context, input, target} z IAM/CVL
        self.generator = generator
        self.tokenizer = tokenizer
        self.rate = 0.05
        self.markers = False

    @staticmethod
    def _inject_diff_unc_markers(source_text: str, target_text: str, error_mark_prob: float = 0.75, false_alarm_prob: float = 0.04) -> str:
        """ Oznacza rzeczywiste różnice między wyjściem kaskady wizyjnej a celem tagami <unc>,
            symulując zachowanie DubiousRegionSelector i ucząc model poprawy także nieoznaczonych błędów. """
        if not source_text or UNC_START in source_text:
            return source_text

        matcher = difflib.SequenceMatcher(None, target_text, source_text)
        marked_parts = []

        for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
            chunk = source_text[j1:j2]
            if not chunk:
                continue

            if tag == "equal":
                for ch in chunk:
                    if ch != " " and random.random() < false_alarm_prob:
                        marked_parts.append(f"{UNC_START}{ch}{UNC_END}")
                    else:
                        marked_parts.append(ch)
            else:
                # Błąd OCR (replace / insert): w ~75% oznaczamy jako <unc>, w ~25% zostawiamy bez tagu (ochrona przed ślepym zaufaniem)
                for ch in chunk:
                    if ch != " " and random.random() < error_mark_prob:
                        marked_parts.append(f"{UNC_START}{ch}{UNC_END}")
                    else:
                        marked_parts.append(ch)

        return "".join(marked_parts)

    def __len__(self):
        return len(self.wiki_texts) + len(self.real_pairs)

    def __getitem__(self, idx):
        if idx < len(self.real_pairs):
            item = self.real_pairs[idx]
            clean_prev = item['context']
            clean_curr = item['target_text']
            source_text = item['input_text']  # Jawne przypisanie tekstu źródłowego
            is_real = True
        else:
            idx_wiki = idx - len(self.real_pairs)
            clean_prev, clean_curr = self.wiki_texts[idx_wiki]
            source_text = clean_curr
            is_real = False

        # Wyciąganie tagu językowego, żeby go nie zgubić przy usuwaniu kontekstu
        lang_tag = "<pl>" if "<pl>" in clean_prev else "<en>"
        clean_prev = clean_prev.replace("<pl>", "").replace("<en>", "").strip()

        # Obsługa kontekstu z poprzednią linijką jako referencja (z kontrolowanym szumem chroniącym przed przeuczeniem)
        if not clean_prev or random.random() < 0.25:
            context_for_model = lang_tag  # Zostawiamy sam tag dla rozpoznania języka
        else:
            clean_prev = clean_prev[-150:]
            if random.random() < 0.5:
                context_for_model = f"{lang_tag} {self.generator.apply_errors(clean_prev, rate=0.05, use_markers=False)}"
            else:
                context_for_model = f"{lang_tag} {clean_prev}"

        # Zaszumianie aktualnego wejścia (ochrona przed prostym kopiowaniem / "ściąganiem" wejścia na wyjście)
        if is_real:
            actual_source = source_text
            is_identical_to_gt = actual_source.strip() == clean_curr.strip()

            if is_identical_to_gt:
                # Jeśli CRNN nie popełnił żadnego błędu, w 65% przypadków dodajemy kontrolowany szum,
                # aby model nie uczył się ślepego kopiowania (35% zostaje czyste dla zachowania poprawnych zdań)
                if random.random() < 0.65:
                    noisy_curr = self.generator.apply_errors(clean_curr, max(self.rate, 0.08), self.markers)
                else:
                    noisy_curr = actual_source
            elif random.random() < 0.25:
                # 25% szansy: bierzemy brudny wynik z OCR i dokładamy trudniejszy szum
                noisy_curr = self.generator.apply_errors(actual_source, self.rate, self.markers)
            else:
                # 75% szansy: autentyczny błąd z kaskady CRNN/CapsNet wzbogacony o realistyczne tagi <unc>
                noisy_curr = (
                    self._inject_diff_unc_markers(actual_source, clean_curr)
                    if self.markers
                    else actual_source
                )
        else:
            # Scenariusz syntetyczny (Wikipedia PL + EN)
            noisy_curr = self.generator.apply_errors(clean_curr, self.rate, self.markers)

        # Generowanie promptu zależnie od języka (żeby model nauczył się obu formatów)
        if lang_tag == "<pl>":
            src = f"kontekst: {context_for_model} popraw ocr: {noisy_curr}"
        else:
            src = f"context: {context_for_model} fix ocr: {noisy_curr}"

        tgt = clean_curr

        m_in = self.tokenizer(src, max_length=512, truncation=True, return_tensors="pt")
        m_tg = self.tokenizer(text_target=tgt, max_length=512, truncation=True, return_tensors="pt")

        labels = m_tg["input_ids"].squeeze(0).clone()

        return {
            "input_ids": m_in["input_ids"].squeeze(0),
            "attention_mask": m_in["attention_mask"].squeeze(0),
            "labels": labels
        }


class CurriculumCallback(TrainerCallback):
    """ Zarządca progresywnego uczenia. Dynamicznie zwiększa poziom trudności zadania w każdej epoce poprzez
        podnoszenie współczynnika błędów aktywację markerów niepewności, co zapobiega overfittingowi modelu ByT5."""
    def __init__(self, dataset):
        self.dataset = dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        ep = int(state.epoch)
        """ 1-2 epoka: lekki szum (nauka literówek)
            3-4 epoka: silny szum + markery (nauka na błędach CapsNetu)
            5-6 epoka: ekstremalny szum (wyciskanie ostatnich procentów) """
        rate = 0.05 if ep < 2 else (0.15 if ep < 4 else 0.2)
        markers = ep >= 2

        self.dataset.rate = rate
        self.dataset.markers = markers
        tqdm.write(f'[Curriculum] Epoka {ep + 1}: Szum {rate * 100:.1f}%, Markery: {markers}')


# Ładujemy metrykę raz, na poziomie modułu
cer_metric = load("cer")
def _compute_word_edit_distance(pred_words: list[str], ref_words: list[str]) -> int:
    """ Oblicza odległość edycyjną Levenshteina na poziomie całych słów (dla metryki WER). """
    n, m = len(pred_words), len(ref_words)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if pred_words[i - 1] == ref_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def _compute_cer_wer_stats(predictions: list[str], references: list[str]) -> dict:
    """ Oblicza pełne statystyki CER, WER oraz Exact Match dla pary list (predykcje, referencje). """
    clean_preds = [re.sub(r'<.*?>', '', str(p)).strip() for p in predictions]
    clean_refs = [re.sub(r'<.*?>', '', str(r)).strip() for r in references]

    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    exact_matches = 0

    for pred, ref in zip(clean_preds, clean_refs):
        total_char_edits += Levenshtein.distance(pred, ref)
        total_ref_chars += len(ref)

        p_words = pred.split()
        r_words = ref.split()
        total_word_edits += _compute_word_edit_distance(p_words, r_words)
        total_ref_words += len(r_words)

        if pred == ref:
            exact_matches += 1

    n_samples = max(1, len(clean_refs))
    cer_val = float(total_char_edits) / float(max(1, total_ref_chars))
    wer_val = float(total_word_edits) / float(max(1, total_ref_words))
    exact_pct = (float(exact_matches) / float(n_samples)) * 100.0

    return {
        "samples": len(clean_refs),
        "cer": round(cer_val, 6),
        "wer": round(wer_val, 6),
        "exact_match_pct": round(exact_pct, 2),
        "char_edits": int(total_char_edits),
        "ref_chars": int(total_ref_chars),
        "word_edits": int(total_word_edits),
        "ref_words": int(total_ref_words),
    }


def compute_metrics(eval_preds, tokenizer=None):
    """ Oblicza CER, WER i Exact Match dla Transformera (ByT5/T5). """
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    # Zastępujemy -100 oraz ID spoza zakresu słownika tokenem PAD przed dekodowaniem
    pad_id = tokenizer.pad_token_id if (tokenizer is not None and tokenizer.pad_token_id is not None) else 0
    vocab_size = len(tokenizer) if tokenizer is not None else 259

    preds = np.where((preds >= 0) & (preds < vocab_size), preds, pad_id)
    labels = np.where((labels >= 0) & (labels < vocab_size), labels, pad_id)

    # Dekodowanie bajtów/znaków na tekst
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Czyszczenie tagów XML/specjalnych (kluczowe dla PHSF i geoms)
    decoded_preds = [re.sub(r'<.*?>', '', p).strip() for p in decoded_preds]
    decoded_labels = [re.sub(r'<.*?>', '', l).strip() for l in decoded_labels]

    stats = _compute_cer_wer_stats(decoded_preds, decoded_labels)
    cer = cer_metric.compute(predictions=decoded_preds, references=decoded_labels)

    return {
        "cer": cer,
        "wer": stats["wer"],
        "exact_match": stats["exact_match_pct"],
    }


def run_transformer_adaptation(json_data_path, model_path, output_path, matrix_path, encoder, language="pl"):
    """ Funkcja do personalizacji modelu ByT5 na błędach specyficznych dla użytkownika.
        Wczytuje wstępnie wytrenowany model i dotrenowuje go na dostarczonych przykładach. """
    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Rozpoczynam adaptację Transformera dla użytkownika.")

    if not os.path.exists(json_data_path):
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] Błąd: Nie znaleziono pliku z danymi do adaptacji: {json_data_path}")
        return

    # Wczytanie danych błędów semantycznych użytkownika
    with open(json_data_path, 'r', encoding='utf-8') as f:
        user_data = json.load(f)

    # Przygotowanie danych w formacie dla Dataset
    lang_tag = f"<{language}>"
    user_pairs = []
    for item in user_data:
        # Formatowanie: wejście (to co widzi wizja) -> cel (poprawny tekst)
        vision_output = next(
            (item[k] for k in ("vision_output", "input_text", "input") if isinstance(item.get(k), str) and item[k].strip()),
            "",
        )
        ground_truth = next(
            (item[k] for k in ("ground_truth", "target_text", "target") if isinstance(item.get(k), str) and item[k].strip()),
            "",
        )
        if not vision_output or not ground_truth:
            continue

        # Symulacja pustego kontekstu, skupiamy się na naprawie słowa/linii
        raw_ctx = item.get("context")
        clean_ctx = re.sub(r"<(pl|en)>", "", raw_ctx).strip() if isinstance(raw_ctx, str) else ""
        user_pairs.append({
            "context": f"{lang_tag} {clean_ctx}".strip(),
            "input_text": vision_output,
            "target_text": ground_truth,
        })

    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Wczytano {len(user_pairs)} próbek do personalizacji.")

    # Weryfikacja dostępności lokalnego checkpointu bazowego z fallbackiem do MODEL_NAME
    if model_path and (os.path.exists(str(model_path)) or str(model_path) == MODEL_NAME):
        resolved_model_path = str(model_path)
    else:
        tqdm.write(f"[{now()}] Brak modelu bazowego w {model_path} — ładuję bazowy {MODEL_NAME}.")
        resolved_model_path = MODEL_NAME

    # Inicjalizacja tokenizatora oraz rejestracja brakujących tokenów specjalnych z zachowaniem kolejności
    tokenizer = ByT5Tokenizer.from_pretrained(resolved_model_path)
    missing_tokens = _ensure_special_tokens(tokenizer)

    # Wczytanie macierzy pomyłek użytkownika (lub bazy) w celu zachowania ciągłości generatora szumu
    if matrix_path and os.path.exists(matrix_path):
        confusion_matrix = np.load(matrix_path)
    else:
        # Fallback do pustej macierzy, jeśli nie podano
        confusion_matrix = np.zeros((len(encoder.char_list) if hasattr(encoder, 'char_list') else 100,
                                     len(encoder.char_list) if hasattr(encoder, 'char_list') else 100))

    # Tworzenie uproszczonego generatora szumu na potrzeby zbioru walidacyjnego (tutaj 100% realnych błędów)
    error_gen = HybridVisualErrorGenerator(
        confusion_matrix,
        encoder.char_list if hasattr(encoder, 'char_list') else [str(i) for i in range(confusion_matrix.shape[0])]
    )

    # Wykorzystujemy ContextualCurriculumDataset, podając do niego puste listy
    train_ds = ContextualCurriculumDataset(wiki_texts=[], real_pairs=user_pairs, generator=error_gen, tokenizer=tokenizer)

    # Niski poziom dodatkowego szumu
    train_ds.rate = 0.05
    train_ds.markers = False

    # Ładowanie modelu bazowego z dopasowaniem rozmiaru osadzeń do pełnego słownika tokenizatora
    target_device = torch.device(DEVICE)
    use_bf16 = target_device.type == "cuda" and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # Dopasowanie modelu ByT5 do pełnego słownika tokenizatora (rozszerzonego o tagi <pl>, <en>, <unc>)
    base_model = _load_byt5_for_seq2seq(
        resolved_model_path,
        len(tokenizer),
        torch_dtype=model_dtype,
    )
    base_model.config.use_cache = False

    """ Konfiguracja LoRA (Low-Rank Adaptation) — zamraża wagi bazowe ByT5 i trenuje
        wyłącznie niskorangowe adaptery (r=16, alpha=32) w dwóch grupach warstw:
        - Projekcje atencji ("q", "k", "v", "o"): kierują uwagę modelu na zaszumione
          fragmenty tekstu OCR oraz obsługują prefixy bilingwalne (<pl>, <en>).
        - Bloki Feed-Forward ("wi_0", "wi_1", "wo"): dopasowują słownictwo i reguły
          gramatyczne do specyfiki pisma użytkownika bez ryzyka halucynacji. """
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
        modules_to_save=["embed_tokens", "lm_head"] if missing_tokens else None,
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )

    # Zastosowanie LoRA na model bazowy
    model = get_peft_model(base_model, lora_config)
    model.enable_input_require_grads()

    # Pokaże ile % parametrów będzie trenowanych
    model.print_trainable_parameters()
    model.to(DEVICE)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8
    )

    # Parametry fine-tuningu (znacznie krótszy i łagodniejszy trening niż główny)
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_path,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        gradient_accumulation_steps=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        fp16=False,
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adafactor",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=10,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=256,
        generation_num_beams=1,
    )

    if len(train_ds) > 1:
        # Obliczamy rozmiary (90% na trening, reszta na walidację)
        train_size = max(1, int(0.9 * len(train_ds)))
        val_size = len(train_ds) - train_size

        # Zapewnia to, że przy każdym uruchomieniu te same próbki trafią do walidacji
        train_ds, val_ds = random_split(
            train_ds,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )

        tqdm.write(f"[{now()}] Podział zakończony: Train={len(train_ds)}, Val={len(val_ds)}")
    else:
        val_ds = train_ds

    adapt_epoch_cb = EpochProgressCallback(stage_name="ByT5 LoRA Adapt")
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=partial(compute_metrics, tokenizer=tokenizer),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
            adapt_epoch_cb,
        ]
    )

    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Rozpoczynam dociąganie wag ByT5.")
    trainer.train()

    # Zapis spersonalizowanego modelu
    os.makedirs(output_path, exist_ok=True)
    trainer.save_model(output_path)
    tokenizer.save_pretrained(output_path)
    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Personalizacja zakończona. Zapisano do: {output_path}")


def run_full_training():
    """ Uruchamia bilingwalny proces treningu ByT5 i zwraca pełne ostateczne wyniki (PL, EN, całość). """
    seed_everything(SEED)
    tqdm.write(f'[{now()}] START: Trening bilingwalny (PL + EN). Urządzenie: {DEVICE}')

    results_dir = globals().get("RESULTS_DIR", os.path.join(os.path.dirname(CHECKPOINT_BASE), "results"))
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    real_pairs_pl = []
    real_pairs_en = []

    # Definiowanie alfabetu (92 znaki + [blank] na indeksie 0)
    chars_raw = [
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
    num_classes_total = len(chars_raw) + 1

    # Ładowanie macierzy pomyłek
    gen_matrix_path = os.path.join(results_dir, "smart_confusion_matrix.npy")
    n_chars = len(chars_raw)
    confusion_matrix = np.zeros((n_chars, n_chars), dtype=np.float32)

    def _load_valid_cm(path: str) -> np.ndarray | None:
        """ Rozbudowana walidacja macierzy pomyłek: sprawdza kształt, typ i sumę. """
        if not path or not os.path.exists(path):
            return None
        try:
            raw_cm = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return None
        if not isinstance(raw_cm, np.ndarray) or raw_cm.ndim != 2:
            return None
        if raw_cm.shape == (n_chars + 1, n_chars + 1):
            # Odcięcie wiersza i kolumny [blank] (indeks 0), aby wyrównać indeksy do chars_raw
            raw_cm = raw_cm[1:, 1:]
        if raw_cm.shape != (n_chars, n_chars):
            return None
        cleaned = np.nan_to_num(raw_cm.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return cleaned if float(np.sum(cleaned)) > 0.0 else None

    loaded_primary = _load_valid_cm(gen_matrix_path)
    if loaded_primary is not None:
        confusion_matrix = loaded_primary
        np.save(CACHE_MATRIX, confusion_matrix)
        tqdm.write(f'[{now()}] Załadowano macierz pomyłek z {gen_matrix_path} (shape={confusion_matrix.shape}).')
    else:
        loaded_cache = _load_valid_cm(CACHE_MATRIX)
        if loaded_cache is not None:
            confusion_matrix = loaded_cache
            tqdm.write(f'[{now()}] Załadowano macierz pomyłek z cache (shape={confusion_matrix.shape}).')

    if float(np.sum(confusion_matrix)) == 0.0:
        tqdm.write(f'[{now()}] Brak niezerowej macierzy pomyłek. Używam zerowej.')

    # Wczytywanie polskich par z RESULTS_DIR (z fallbackiem do BASE_DIR)
    pl_json_path = os.path.join(results_dir, "transformer_train_pl_pages.json")
    if not os.path.exists(pl_json_path):
        pl_json_path = os.path.join(BASE_DIR, "transformer_train_pl_pages.json")

    if os.path.exists(pl_json_path):
        with open(pl_json_path, 'r', encoding='utf-8') as f:
            real_pairs_pl = json.load(f)
        tqdm.write(f'[{now()}] Wczytano {len(real_pairs_pl)} polskich par z {pl_json_path}.')
    else:
        tqdm.write(f'[{now()}] Nie znaleziono pliku z polskimi parami ({pl_json_path}).')

    # Wczytywanie wygenerowanych wcześniej par angielskich (IAM)
    en_json_path = CACHE_PAIRS if os.path.exists(CACHE_PAIRS) else os.path.join(results_dir, "real_context_pairs.json")
    if os.path.exists(en_json_path):
        with open(en_json_path, 'r', encoding='utf-8') as f:
            real_pairs_en = json.load(f)
        tqdm.write(f'[{now()}] Wczytano {len(real_pairs_en)} angielskich par z {en_json_path}.')
    else:
        tqdm.write(f'[{now()}] Nie znaleziono pliku z angielskimi parami ({en_json_path}).')

    def _tag_pairs(raw_pairs, lang_tag):
        """ Dodaje tag językowy do kontekstu i filtruje niekompletne wpisy. """
        tagged = []
        skipped = 0
        for p in raw_pairs:
            src = p.get("input_text") if "input_text" in p else p.get("input")
            tgt = p.get("target_text") if "target_text" in p else p.get("target")
            if not isinstance(src, str) or not isinstance(tgt, str) or not src.strip() or not tgt.strip():
                skipped += 1
                continue
            raw_ctx = p.get("context")
            clean_ctx = re.sub(r"<(pl|en)>", "", raw_ctx).strip() if isinstance(raw_ctx, str) else ""
            tagged.append({
                "context": f"{lang_tag} {clean_ctx}".strip(),
                "input_text": src.strip(),
                "target_text": tgt.strip(),
            })
        if skipped:
            tqdm.write(f"[{now()}] Pominięto {skipped} niekompletnych wpisów dla {lang_tag}.")
        return tagged

    # Podział na train/val przed oversamplingiem, żeby uniknąć wycieku duplikatów do walidacji
    tagged_pl = _tag_pairs(real_pairs_pl, "<pl>")
    tagged_en = _tag_pairs(real_pairs_en, "<en>")

    if len(tagged_pl) > 1:
        train_pl, val_pl = random_split(tagged_pl, [0.95, 0.05], generator=torch.Generator().manual_seed(SEED))
        train_pl, val_pl = list(train_pl), list(val_pl)
    else:
        train_pl, val_pl = tagged_pl, []

    if len(tagged_en) > 1:
        train_en, val_en = random_split(tagged_en, [0.95, 0.05], generator=torch.Generator().manual_seed(SEED))
        train_en, val_en = list(train_en), list(val_en)
    else:
        train_en, val_en = tagged_en, []

    num_en = len(train_en)
    num_pl = len(train_pl)

    if num_pl > 0:
        if num_en > 0 and num_pl < num_en:
            multiplier = max(1, num_en // num_pl)
            train_pl = train_pl * multiplier
            tqdm.write(f'[{now()}] Wykonano oversampling danych PL (x{multiplier}).')
        elif num_en == 0 and num_pl < 250:
            multiplier = max(1, 250 // num_pl)
            train_pl = train_pl * multiplier
            tqdm.write(f'[{now()}] Wykonano oversampling danych PL (x{multiplier}) dla równowagi z korpusem Wiki.')

    train_real = train_pl + train_en
    val_real = val_pl + val_en
    random.shuffle(train_real)

    # Inicjalizacja Transformera ByT5 z tokenami specjalnymi
    tokenizer = ByT5Tokenizer.from_pretrained(MODEL_NAME)
    _ensure_special_tokens(tokenizer)

    # Przenosimy model na GPU i ustawiamy precyzję bfloat16, jeśli jest dostępna (chroni przed NaN w ByT5)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # Dodajemy Dropout 15% w celu lepszego generalizowania na błędach HCR i uniknięcia overfittingu
    model_byt5 = _load_byt5_for_seq2seq(
        MODEL_NAME,
        len(tokenizer),
        torch_dtype=model_dtype,
        dropout_rate=0.15,
    ).to(DEVICE)
    model_byt5.config.use_cache = False

    # Ładowanie bilingwalnej Wikipedii, dzielimy jeden artykuł na dwie sąsiednie linie kontekstu
    tqdm.write(f'[{now()}] Pobieranie bilingwalnej Wikipedii.')
    wiki_combined_pairs = []
    try:
        wiki_pl = load_dataset("wikimedia/wikipedia", "20231101.pl", split="train", streaming=True)
        wiki_en = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        pl_iter, en_iter = iter(wiki_pl), iter(wiki_en)

        def _next_paired_chunks(iterator):
            for sample in iterator:
                txt = re.sub(r'\s+', ' ', sample.get('text', '')).strip()
                if len(txt) >= 80 and not txt.startswith('='):
                    split_pt = txt.rfind(' ', 35, min(160, len(txt) - 25))
                    if split_pt == -1:
                        split_pt = len(txt) // 2
                    prev_chunk = txt[:split_pt].strip()
                    curr_chunk = txt[split_pt:split_pt + 180].strip()
                    if len(prev_chunk) >= 15 and len(curr_chunk) >= 15:
                        return prev_chunk, curr_chunk
            return None, None

        target_wiki_pairs = max((len(train_real) + len(val_real)) * 3, 1000)
        while len(wiki_combined_pairs) < target_wiki_pairs:
            p1, p2 = _next_paired_chunks(pl_iter)
            e1, e2 = _next_paired_chunks(en_iter)
            if p1 and p2:
                wiki_combined_pairs.append((f"<pl> {p1}", p2))
            if len(wiki_combined_pairs) < target_wiki_pairs and e1 and e2:
                wiki_combined_pairs.append((f"<en> {e1}", e2))
            if not (p1 and p2) and not (e1 and e2):
                break
    except KeyboardInterrupt:
        tqdm.write(f'[{now()}] Przerwano pobieranie Wikipedii przez użytkownika.')
    except FileNotFoundError as fnf_error:
        tqdm.write(f'[{now()}] Nie znaleziono pliku z Wikipedią: {fnf_error}')
    except (ConnectionError, TimeoutError, RuntimeError, ValueError, OSError) as e:
        tqdm.write(f'[{now()}] Problem podczas pobierania strumienia Wikipedii: {e}')
    except Exception as e:
        tqdm.write(f'[{now()}] Nieznany problem podczas pobierania strumienia Wikipedii: {e}')

    tqdm.write(f'[{now()}] Przygotowano {len(wiki_combined_pairs)} par z Wikipedii oraz {len(train_real)} train / {len(val_real)} val par rzeczywistych.')

    # Podział na train/val wyłącznie dla Wikipedii + limit rozmiaru walidacji
    if len(wiki_combined_pairs) > 1:
        val_wiki_len = min(300, max(1, int(0.05 * len(wiki_combined_pairs))))
        train_wiki_len = len(wiki_combined_pairs) - val_wiki_len
        train_wiki, val_wiki = random_split(
            wiki_combined_pairs, [train_wiki_len, val_wiki_len], generator=torch.Generator().manual_seed(SEED)
        )
    else:
        train_wiki, val_wiki = wiki_combined_pairs, []

    error_gen = HybridVisualErrorGenerator(confusion_matrix, chars_raw)

    train_ds = ContextualCurriculumDataset(list(train_wiki), train_real, error_gen, tokenizer)
    val_ds = ContextualCurriculumDataset(list(val_wiki), val_real, error_gen, tokenizer)
    val_ds.rate = 0.10
    val_ds.markers = True

    if len(val_ds) == 0 and len(train_ds) > 1:
        train_ds, val_ds = random_split(
            train_ds,
            [len(train_ds) - 1, 1],
            generator=torch.Generator().manual_seed(SEED)
        )

    # Wstępne wygenerowanie próbek walidacyjnych raz, aby nie zmieniały się w trakcie treningu
    random.seed(SEED)
    np.random.seed(SEED)
    fixed_val_ds = [val_ds[i] for i in range(len(val_ds))]

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model_byt5,
        label_pad_token_id=-100,
        pad_to_multiple_of=8
    )

    """ Konfiguracja parametrów treningu Seq2Seq dla modelu ByT5:
        - Precyzja bfloat16 zamiast fp16 chroni przed przepełnieniem i wartościami NaN w ByT5.
        - Efektywny rozmiar batcha wynosi 32 oraz optymalizator Adafactor ograniczają zużycie
            pamięci VRAM bez utraty stabilności zbieżności.
        - Regularyzacja przez label_smoothing_factor=0.1 i weight_decay=0.01 zapobiega przeuczeniu na zaszumionych
            danych HCR i stabilizuje rozkład logitów lepiej niż destrukcyjne przycinanie wag.
        - Ewaluacja po każdej epoce uruchamia generację autoregresyjną i zapisuje najlepszy checkpoint wg metryki CER. """
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=6,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        gradient_accumulation_steps=32,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=3e-4,
        weight_decay=0.01,
        label_smoothing_factor=0.1,
        predict_with_generate=True,
        generation_max_length=256,
        generation_num_beams=1,
        fp16=False,
        bf16=use_bf16,
        optim="adafactor",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=20,
        report_to="mlflow",
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
    )

    # Usuwamy pruning
    epoch_cb = EpochProgressCallback(stage_name="ByT5 Main")
    trainer = Seq2SeqTrainer(
        model=model_byt5,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=fixed_val_ds,
        processing_class=tokenizer,
        compute_metrics=partial(compute_metrics, tokenizer=tokenizer),
        data_collator=data_collator,
        callbacks=[
            CurriculumCallback(train_ds),
            EarlyStoppingCallback(early_stopping_patience=2),
            epoch_cb,
        ]
    )

    tqdm.write(f'[{now()}] Uruchamianie treningu.')
    train_output = trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Pełna ostateczna ewaluacja najlepszego checkpointu (przed vs po korekcie ByT5)
    best_model = trainer.model
    best_model.eval()

    def _evaluate_real_split(pairs_subset: list[dict], split_label: str) -> dict:
        """ Sprawdza metryki CER, WER i Exact Match dla podzbioru walidacyjnego (PL, EN lub całość). """
        if not pairs_subset:
            return {
                "split": split_label,
                "samples": 0,
                "baseline": {},
                "refined": {},
                "cer_abs_gain": 0.0,
                "cer_rel_gain_pct": 0.0,
                "wer_abs_gain": 0.0,
                "wer_rel_gain_pct": 0.0,
                "examples": [],
            }

        # Przygotowanie promptów dla modelu ByT5 w formacie kontekst + wejście -> oczekiwany cel
        prompts = []
        raw_inputs = []
        targets = []
        for item in pairs_subset:
            ctx = (item.get("context") or "<en>").strip()
            noisy_txt = item["input_text"]
            tgt_txt = item["target_text"]
            if ctx.startswith("<pl>"):
                prompts.append(f"kontekst: {ctx} popraw ocr: {noisy_txt}")
            else:
                prompts.append(f"context: {ctx} fix ocr: {noisy_txt}")
            raw_inputs.append(noisy_txt)
            targets.append(tgt_txt)

        # Ewaluacja po 1 próbce, aby uniknąć OOM na 6 GB VRAM
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        refined_outputs = []
        eval_bs = 1
        with torch.inference_mode():
            for start_idx in range(0, len(prompts), eval_bs):
                batch_prompts = prompts[start_idx:start_idx + eval_bs]
                enc = tokenizer(
                    batch_prompts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(DEVICE)
                gen_ids = best_model.generate(
                    **enc,
                    max_new_tokens=256,
                    num_beams=2,
                    length_penalty=1.1,
                    repetition_penalty=1.15,
                    early_stopping=True,
                    use_cache=True,
                )
                decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                refined_outputs.extend([re.sub(r'<.*?>', '', d).strip() for d in decoded])
                del enc, gen_ids

        # Obliczanie statystyk CER, WER i Exact Match dla surowych wejść vs oczekiwanych celów oraz dla wyjść po korekcie
        baseline_stats = _compute_cer_wer_stats(raw_inputs, targets)
        refined_stats = _compute_cer_wer_stats(refined_outputs, targets)

        cer_abs_gain = round(baseline_stats["cer"] - refined_stats["cer"], 6)
        cer_rel_gain = round(
            ((baseline_stats["cer"] - refined_stats["cer"]) / max(baseline_stats["cer"], 1e-8)) * 100.0, 2
        )
        wer_abs_gain = round(baseline_stats["wer"] - refined_stats["wer"], 6)
        wer_rel_gain = round(
            ((baseline_stats["wer"] - refined_stats["wer"]) / max(baseline_stats["wer"], 1e-8)) * 100.0, 2
        )

        # Zwrócenie przykładowych 5 próbek wejściowych, oczekiwanych i wyjściowych po korekcie
        examples = [
            {
                "input": re.sub(r'<.*?>', '', inp).strip(),
                "refined": ref,
                "target": tgt,
            }
            for inp, ref, tgt in zip(raw_inputs[:5], refined_outputs[:5], targets[:5])
        ]

        return {
            "split": split_label,
            "samples": len(targets),
            "baseline": baseline_stats,
            "refined": refined_stats,
            "cer_abs_gain": cer_abs_gain,
            "cer_rel_gain_pct": cer_rel_gain,
            "wer_abs_gain": wer_abs_gain,
            "wer_rel_gain_pct": wer_rel_gain,
            "examples": examples,
        }

    # Pełna ewaluacja podzbiorów walidacyjnych PL, EN i całości
    eval_pl = _evaluate_real_split(val_pl, "PL_REAL_VAL")
    eval_en = _evaluate_real_split(val_en, "EN_REAL_VAL")
    eval_real_all = _evaluate_real_split(val_real, "ALL_REAL_VAL")
    fixed_val_metrics = trainer.evaluate(eval_dataset=fixed_val_ds, metric_key_prefix="final_val")

    final_report = {
        "model_dir": OUTPUT_DIR,
        "best_checkpoint": getattr(trainer.state, "best_model_checkpoint", OUTPUT_DIR),
        "best_val_cer": getattr(trainer.state, "best_metric", None),
        "train_runtime_sec": round(float(train_output.metrics.get("train_runtime", 0.0)), 2),
        "fixed_val_metrics": fixed_val_metrics,
        "splits": {
            "PL": eval_pl,
            "EN": eval_en,
            "ALL_REAL": eval_real_all,
        },
    }

    for key in ("PL", "EN", "ALL_REAL"):
        sp = final_report["splits"][key]
        if sp["samples"] > 0:
            tqdm.write(
                f"[{now()}] [ByT5 FINAL {sp['split']} | N={sp['samples']}] "
                f"CER: {sp['baseline']['cer']:.4f} -> {sp['refined']['cer']:.4f} ({sp['cer_rel_gain_pct']:+.2f}%) | "
                f"WER: {sp['baseline']['wer']:.4f} -> {sp['refined']['wer']:.4f} ({sp['wer_rel_gain_pct']:+.2f}%) | "
                f"ExactMatch: {sp['baseline']['exact_match_pct']:.2f}% -> {sp['refined']['exact_match_pct']:.2f}%"
            )

    report_paths = [
        os.path.join(results_dir, "final_transformer_results.json"),
        os.path.join(OUTPUT_DIR, "final_transformer_results.json"),
    ]
    for r_path in report_paths:
        with open(r_path, "w", encoding="utf-8") as f:
            json.dump(final_report, f, ensure_ascii=False, indent=2)

    try:
        if "mlflow" in globals():
            mlflow_flat = {}
            for key in ("PL", "EN", "ALL_REAL"):
                sp = final_report["splits"][key]
                if sp["samples"] > 0:
                    prefix = key.lower()
                    mlflow_flat[f"final_{prefix}_baseline_cer"] = sp["baseline"]["cer"]
                    mlflow_flat[f"final_{prefix}_refined_cer"] = sp["refined"]["cer"]
                    mlflow_flat[f"final_{prefix}_cer_rel_gain_pct"] = sp["cer_rel_gain_pct"]
                    mlflow_flat[f"final_{prefix}_baseline_wer"] = sp["baseline"]["wer"]
                    mlflow_flat[f"final_{prefix}_refined_wer"] = sp["refined"]["wer"]
            if mlflow_flat:
                if mlflow.active_run() is not None:
                    mlflow.log_metrics(mlflow_flat)
                else:
                    with mlflow.start_run(run_name="ByT5_Final_Evaluation"):
                        mlflow.log_metrics(mlflow_flat)
    except Exception as e:
        tqdm.write(f'[{now()}] Warning: Nie udało się zapisać końcowych metryk do MLflow: {e}')

    tqdm.write(f'[{now()}] Trening i pełna ewaluacja zakończone. Raport zapisany w {report_paths[0]}')
    return final_report


def _load_byt5_for_seq2seq(model_source: str, vocab_size: int, **kwargs) -> T5ForConditionalGeneration:
    """Ładuje model ByT5 w bezpiecznej precyzji z zachowaniem powiązania wag shared.weight <-> lm_head.weight."""
    kwargs.pop("tie_word_embeddings", None)
    if "torch_dtype" not in kwargs and "dtype" not in kwargs:
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        kwargs["torch_dtype"] = torch.bfloat16 if use_bf16 else torch.float32
    kwargs.setdefault("low_cpu_mem_usage", True)

    model = T5ForConditionalGeneration.from_pretrained(model_source, **kwargs)
    if model.get_input_embeddings().num_embeddings != vocab_size:
        model.resize_token_embeddings(vocab_size)
    if getattr(model.config, "tie_word_embeddings", True):
        model.tie_weights()
    return model


if __name__ == "__main__":
    run_full_training()
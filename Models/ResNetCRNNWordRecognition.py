import gc
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import sys
import time
from typing import cast, List, Union, Tuple
from Data.CapsNetCropsExport import CognitiveSegmentationAgent
import albumentations as alb
from albumentations.pytorch import ToTensorV2
import cv2 as cv
import h5py
from Levenshtein import distance as edit_distance
import mlflow
from mlflow.exceptions import MlflowException
import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as func
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from torch.utils.tensorboard import SummaryWriter
import torchvision.models as models
from torchvision.ops import DeformConv2d
from tqdm import tqdm

cv.setNumThreads(0)
cv.ocl.setUseOpenCL(False)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from Preprocessing.Preprocessing import Preprocessing  # type: ignore
from Data.PolishSyntheticWords import (
    PolishSyntheticDataset,
    build_length_balanced_sampler,
    calibrate_blank_threshold,
    generate_final_report,
    get_full_htr_char_list,
    load_sjp_dictionary,
    optimize_uncertainty_thresholds,
)

try:
    from run_all import epoch_progress_bar
except ImportError:
    def epoch_progress_bar(iterable, total_epochs: int, stage_name: str, initial: int = 0):
        return tqdm(
            iterable,
            total=total_epochs,
            initial=initial,
            desc=f"{stage_name} | Epoki",
            unit="ep",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
            dynamic_ncols=True,
            file=sys.stderr,
        )

def now():
    """ Zwraca aktualny czas w formacie HH:MM:SS, używany do logowania postępu treningu i debugowania. """
    return time.strftime('%H:%M:%S')

# Konfiguracja środowiska
IS_DOCKER = os.path.exists('/.dockerenv')

if IS_DOCKER:
    BASE_PATH = "/app"
    DATA_ROOT = os.getenv("BASE_DIR", "/app/Data")
    OUTPUT_BASE = os.path.join(BASE_PATH, "output_data")
    OUTPUT_NPZ = os.path.join(DATA_ROOT, "dataset.npz")
else:
    BASE_PATH = os.path.expanduser("~/OCR/HandwrittenTextRecognition")
    DATA_ROOT = os.path.join(BASE_PATH, "data")
    OUTPUT_BASE = os.path.join(BASE_PATH, "output_data")
    OUTPUT_NPZ = os.path.join(os.path.expanduser("~/OCR"), "PHSF", "dataset.npz")

SJP_DICTIONARY = os.path.join(DATA_ROOT, "clean_corpus.txt")

# Konfiguracja workerów (przeszedłem na Linux, więc więcej)
WORKERS_MAIN = 4 # Augmentacje, więc więcej workerów, żeby je szybciej przygotować
WORKERS_FINE = 2 # Model SWA przechowuje więcej wag w pamięci, więc ograniczamy liczbę workerów, żeby nie zabrakło RAMu

# Urządzenie
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Podstawowa ścieżka do zbioru IAM
RAW_SOURCE_DIR = os.path.normpath(os.path.join(DATA_ROOT, "iam_words", "words"))

# Checkpointy i wyniki
CHECKPOINT_FOLDER = os.path.normpath(os.path.join(OUTPUT_BASE, "checkpoints", "hwr"))
CHECKPOINT_PATH = os.path.join(CHECKPOINT_FOLDER, "WordLevelResNetCRNN.pth")
CER_PATH = os.path.join(CHECKPOINT_FOLDER, "best_cer_model.pth")

# Pliki baz danych H5
IAM_WORDS_H5_PATH = os.path.join(DATA_ROOT, "clean_dataset_processed.h5")

# Pozostałe ścieżki pomocnicze
MAIN_PHASE_COMPLETE_FILE = os.path.join(CHECKPOINT_FOLDER, "main_complete.txt")
FINE_COMPLETE_FILE = os.path.join(CHECKPOINT_FOLDER, "fine_complete.txt")
ALIGNMENT_COMPLETE_FILE = os.path.join(CHECKPOINT_FOLDER, "alignment_complete.txt")
CAPSNET_DATA_DIR = os.path.normpath(os.path.join(OUTPUT_BASE, "crnn_crops"))
VISUAL_DEBUG_DIR = os.path.join(CHECKPOINT_FOLDER, "visual_debug_CRNN")
LOG_DIR = os.path.join(CHECKPOINT_FOLDER, "logs")

os.makedirs(CHECKPOINT_FOLDER, exist_ok=True)
os.makedirs(VISUAL_DEBUG_DIR, exist_ok=True)
os.makedirs(CAPSNET_DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

DIV_FACTOR = 20
IAM_MEAN = (0.8491,)
IAM_STD = (0.2259,)

BATCH_SIZE = 4
ACCUMULATION_STEPS_MAIN = 16
ACCUMULATION_STEPS_FINE = 8

# Gwarancja determinizmu (reszta już dzieje się w innych metodach)
g = torch.Generator()

EPOCHS_MAIN = 17
PATIENCE_MAIN = 5
LR_MAIN = 2.5e-4 # Przy 5e-5 model szybko utknął w lokalnym minimum, 1e-4 to za mało, a 2.5e-4 pozwala na stabilny spadek straty osiągając ostatecznie lepszy wynik
PCT_START = 0.15 # 3 epoki na znalezienie dobrego kierunku

EPOCHS_FINE_TUNE = 8
EPOCHS_ALIGN = 3

def worker_init_fn(worker_id):
    """ Każdy worker otrzymuje unikalny seed oparty na globalnym seedzie, co zapewnia różnorodność augmentacji i losowego próbkowania,
        jednocześnie zachowując deterministyczność. """
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class VisualAttention(nn.Module):
    """ Mechanizm wizualnej uwagi pełniący funkcję poolingu. Zastępuje standardowe uśrednianie mechanizmem uczącym.
        Dla każdego kroku czasowego sieć wyznacza wagi ważności, decydując, które fragmenty w pionie zawierają istotne cechy znaku, a które są tłem lub szumem.
        1. Wejście: Mapa cech z ResNet.
        2. Analiza: Warstwa konwolucyjna ocenia ważność każdego piksela.
        3. Filtracja: Softmax normalizuje wagi wzdłuż wymiaru wysokości.
        4. Wyjście: Ważona suma cech - sekwencja 1D gotowa dla GRU. """
    def __init__(self, channels):
        super(VisualAttention, self).__init__()
        self.attn = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        # Jeden parametr wystarczy, bo operujemy na mapie wyników
        self.prelu = nn.PReLU(1) 
    
    def forward(self, x):
        # Generujemy surowe wyniki ważności
        scores = self.attn(x)
        
        # PRELU pozwala sieci nauczyć się progu "nieistotności", gdzie wartości poniżej pewnego poziomu są traktowane jako szum, a powyżej jako istotne cechy.
        scores = self.prelu(scores)
        
        # Softmax wzdłuż wysokości
        weights = torch.softmax(scores, dim=2)

        # Ważona suma cech w pionie
        output = (x * weights).sum(dim=2)
        
        return output


class CRAMBlock(nn.Module):
    """ Customized Residual Attention Module — odszumia tło zniszczonych dokumentów i uwydatnia pismo. """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)

        # Definiujemy PReLU jako warstwę, żeby PyTorch wiedział, gdzie trzymać wagi
        self.prelu_main = nn.PReLU(channels)

        # Uwaga kanałowa
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1, bias=False),
            nn.PReLU(channels // 8),
            nn.Conv2d(channels // 8, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # Uwaga przestrzenna
        self.sa = nn.Sequential(
            # Trochę zmniejszam, bo traktuje małe kropki jako szum
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        res = x
        x = self.prelu_main(self.bn1(self.conv1(x)))

        # Aplikacja uwagi kanałowej
        x = x * self.ca(x)

        # Aplikacja uwagi przestrzennej
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        sa_in = torch.cat([max_out, avg_out], dim=1)
        x = x * self.sa(sa_in)

        return x + res


class EnhancedBiLSTM(nn.Module):
    """ Zapewnia stabilną dystrybucję cech i lepszą pamięć długoterminową.
        Zapobiega zanikaniu gradientu w długich słowach. """
    def __init__(self, input_size, hidden_size, num_layers=2):
        super().__init__()
        # Dropout aż 0.5, żeby sieć nie polegała nadmiernie na LSTM, które ma tendencje do robienia dużych zmian
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, bidirectional=True, batch_first=False, dropout=0.1 if num_layers > 1 else 0)
        self.layer_norm = nn.LayerNorm(hidden_size * 2)

        # Inicjalizacja wag
        for name, param in self.lstm.named_parameters():
            if 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0)
                n = param.size(0)

                # Forget gate bias
                param.data[n // 4:n // 2].fill_(1.0)

    def flatten_parameters(self):
        """ Przekierowanie wywołania do bazowego LSTM dla optymalizacji cuDNN. """
        self.lstm.flatten_parameters()

    def forward(self, x):
        self.lstm.flatten_parameters() 
        output, hidden = self.lstm(x)

        # Aktywacja layer_norm dla stabilizacji wyjścia z sieci rekurencyjnej
        output = self.layer_norm(output)

        return output, hidden
        

class DeformableFeatureExtractor(nn.Module):
    """ Uelastycznia linie ekstrakcji cech, pozwalając na śledzenie pochyłego atramentu. """
    def __init__(self, channels):
        super().__init__()
        # Sieć uczy się, jak wykrzywić pole widzenia
        self.offset_conv = nn.Conv2d(channels, 2 * 3 * 3, kernel_size=3, padding=1, bias=False)
        self.dcn = DeformConv2d(channels, channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU(channels)

    def forward(self, x):
        offsets = self.offset_conv(x)
        x = self.dcn(x, offsets)
        return self.prelu(self.bn(x))


class ResNetCRNN(nn.Module):
    """ Hybrydowa architektura percepcji wizualnej i geometrycznej. Model pełni rolę modułu wizyjnego,
        którego celem jest ekstrakcja surowych cech optycznych i przekształcenie ich dla oceny dekodera językowego.
        Architektura składa się z 4 głównych modułów:
        1. ScRN-STN - Geometryczna Rektyfikacja:
           - Adaptacyjna normalizacja obrazu wykorzystująca lekką sieć lokalizującą CNN.
           - Wymusza symetryczne ułożenie punktów kontrolnych względem osi centralnej tekstu.
        2. ResNet-18 Backbone - Inwariantność Kształtu:
           - Rdzeń splotowy ze zmodyfikowanymi krokami (2, 1).
           - Stała wysokość mapy cech pozwala zachować pionową integralność znaków.
        3. CRAM - Wyostrzanie Atramentu:
           - Zintegrowany moduł uwagi przestrzennej i kanałowej bezpośrednio w CNN. 
             Odszumia tło i uwydatnia krawędzie liter.
        4. BiLSTM - Modelowanie Sekwencji Wizualnej i Ligatur:
           - Dwuwarstwowa sieć rekurencyjna analizująca płynność i dynamikę pisma.
           - Zabezpieczona Dropoutem przed generowaniem tzw. bełkotu. """
    def __init__(self, num_classes):
        super().__init__()

        # Sekwencja mapowania cech dla RNN (Stabilizator Przestrzeni)
        self.map_to_seq = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # ResNet-18 Backbone
        resnet = models.resnet18(weights='DEFAULT')
        
        """ Zmniejsza obraz 2-krotnie w obu osiach bezpośrednio na wejściu.
            Szybko redukuje rozdzielczość obrazu, co drastycznie oszczędza VRAM i pozwala 
            warstwom splotowym budować podstawowe cechy lokalne na większym polu widzenia. """
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        """ W 2 warstwie model ostatecznie redukuje szerokość do pożądanego rozmiaru. Zapobiega to zjawisku
            CTC Collapse przy długich słowach, ponieważ generuje 4-krotnie krótszą sekwencję dla BiLSTM.
            Jednocześnie poszerza fizyczne pole widzenia pojedynczej klatki, by obejmowała całą literę/zbitkę. """
        resnet.layer2[0].conv1.stride = (2, 1)
        if resnet.layer2[0].downsample is not None:
            resnet.layer2[0].downsample[0].stride = (2, 1)

        """ W 3 warstwie redukujemy tylko wysokość (2, 1). Oś szerokości zostaje zamrożona. 
            To kluczowe dla uniknięcia "minim counting problem" (mylenia m, n, u, i).
            Dzięki temu BiLSTM otrzymuje 2x więcej kroków czasowych, co pozwala mu
            precyzyjnie policzyć pionowe pociągnięcia pióra zamiast zlewać je w "m" lub "M". """
        resnet.layer3[0].conv1.stride = (2, 1)
        if resnet.layer3[0].downsample is not None:
            resnet.layer3[0].downsample[0].stride = (2, 1)

        """ Brak jakiejkolwiek redukcji wymiarów. Ostatnia warstwa ResNeta skupia się wyłącznie 
            na ekstrakcji najgłębszych, abstrakcyjnych cech semantycznych w zachowanej
            ostatecznej rozdzielczości (wysokość zredukowana 16-krotnie, szerokość 4-krotnie). """
        resnet.layer4[0].conv1.stride = (1, 1)
        if resnet.layer4[0].downsample is not None:
            resnet.layer4[0].downsample[0].stride = (1, 1)

        # Sekwencja CNN
        self.cnn = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            nn.GELU(),
            
            # MaxPool kompresuje wyłącznie wysokość. Szerokość zostaje nietknięta, aby zachować ciągłość poziomą znaków zaraz po pierwszej warstwie splotowej.
            nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)), 
            
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
            
            # Konwolucja deformowalna, która uczy się przewidywać przesunięcia i każe sieci zwracać uwagę na tak wyliczone piksele zamiast sztywno ustalać.
            DeformableFeatureExtractor(512),

            # Moduł uwagi zintegrowany w CNN. Odszumia tło i uwydatnia krawędzie atramentu bezpośrednio przed przekazaniem mapy cech do warstw rekurencyjnych.
            CRAMBlock(512)
        )
        
        # Inicjalizacja wertykalnego mechanizmu uwagi zdefiniowanego w tekście pracy
        self.attention = VisualAttention(256)

        """ Spatial dropout - wyłączanie całych kanałów cech, nie pojedynczych pikseli, co wymusza na modelu
            uczenie się bardziej odpornych reprezentacji znaków. """
        self.spatial_drop = nn.Dropout1d(p=0.15)

        # Uproszczona projekcja do wymiaru wejściowego BiLSTM
        self.p = 0.1
        self.projection = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=1), # Wejście 256 (z warstwy uwagi), wyjście 128 (redukcja o połowę)
            nn.GELU(),
            nn.Dropout1d(self.p)
        )

        # Modelowanie sekwencji
        self.rnn = EnhancedBiLSTM(128, 512, num_layers=2)

        # Regularyzacja Głowicy (Dropout)
        self.dropout = nn.Dropout(0.2)

        # Wyjście klasyfikatora
        self.output = nn.Linear(1024, num_classes)

        """ Pomocnicza głowica projekcyjna Contrastive (1024 -> 256 -> 128) z aktywacją GELU.
            Rzutuje cechy sekwencyjne 1024D do przestrzeni wektorowej 128D na potrzeby
            strat pomocniczych i metrycznych podczas treningu oraz wyrównania cech.
            Parametr contrastive_alpha (wartość początkowa 0.7) jest uczącym się współczynnikiem
            wagowym tej gałęzi. Wywołanie _init_rnn_weights() inicjalizuje wagi warstw rekurencyjnych. """
        self.contrastive_projection = nn.Sequential(
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Linear(256, 128)
        )

        self.contrastive_alpha = nn.Parameter(torch.tensor(0.7))
        self._init_rnn_weights()

    def _init_rnn_weights(self):
        for name, param in self.rnn.named_parameters():
            if 'weight_ih' in name or 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias_ih' in name or 'bias_hh' in name:
                with torch.no_grad():
                    param.fill_(0)
                    # Efektywny bias forget gate = 1.0 (bias_ih=0, bias_hh=1.0), bez zmiany layer_norm.bias
                    if 'bias_hh' in name:
                        n = param.size(0)
                        param[n // 4:n // 2].fill_(1.0)
            elif 'bias' in name:
                with torch.no_grad():
                    param.fill_(0)

    def forward(self, x, return_embeddings=False, return_context=False, return_stn=False, return_full_context=False):
        # Zachowujemy wejście jako referencję dla gałęzi return_stn (kompatybilność z CapsNetCropsExport)
        stn_img = x

        # Ekstrakcja cech z ResNet
        x = self.cnn(x)

        # Stabilizacja i redukcja kanałów
        x = self.map_to_seq(x)

        # Zgniecenie osi wysokości (używamy uwagi wyliczającej wagi dla wierszy zamiast sztywnego view)
        x = self.attention(x)

        # Aplikacja Spatial Dropout
        x = self.spatial_drop(x)

        # Projekcja do wejścia BiLSTM
        x = self.projection(x)

        # Permute na format RNN
        x_rnn = x.permute(2, 0, 1).float()

        with torch.amp.autocast('cuda', enabled=False):
            recurrent_features, *_ = self.rnn(x_rnn)

            # Aplikacja warstwy Dropout przed klasyfikatorem (Klucz do pozbycia się bełkotu)
            recurrent_features_dropped = self.dropout(recurrent_features)
            log_probs = self.output(recurrent_features_dropped)

        # Routing tensorów
        if return_stn and return_context:
            return log_probs, recurrent_features.permute(1, 0, 2), stn_img
        if return_stn:
            return log_probs, stn_img
        if return_context or return_full_context:
            return log_probs, recurrent_features.permute(1, 0, 2)
        if return_embeddings:
            pooled = recurrent_features.mean(dim=0)
            embeddings = self.contrastive_projection(pooled)
            return log_probs, embeddings

        return log_probs

    def load_weights(self, checkpoint_path, device=torch.device('cuda')):
        if not os.path.exists(checkpoint_path):
            tqdm.write(f" Brak pliku wag: {checkpoint_path}")
            return 0

        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

            if isinstance(checkpoint, dict):
                state_dict = checkpoint.get('model_state', checkpoint.get('state_dict', checkpoint))
            else:
                state_dict = checkpoint

            model_dict = self.state_dict()

            pretrained_dict = {
                k: v for k, v in state_dict.items()
                if k in model_dict and v.size() == model_dict[k].size()
            }

            skipped = [k for k, v in state_dict.items() if k in model_dict and v.size() != model_dict[k].size()]

            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict, strict=False)

            if skipped:
                tqdm.write(f"Pominięto warstwy z powodu zmiany rozmiaru (prawdopodobnie przez nowy alfabet): {skipped}")

            tqdm.write(f"[{time.strftime('%H:%M:%S')}] Pomyślnie załadowano {len(pretrained_dict)} warstw.")
            self.to(device)

            return checkpoint.get('epoch', 0) if isinstance(checkpoint, dict) else 0

        except FileNotFoundError:
            tqdm.write(f"[{now()}] Brak pliku checkpointa w {checkpoint_path}. Rozpoczynam od zera.")
            return 0
        except RuntimeError as re:
            tqdm.write(f"[{now()}] Błąd urządzenia (CUDA/CPU) podczas ładowania wag: {re}")
            return 0
        except Exception as e:
            tqdm.write(f"[{now()}] Nieoczekiwany błąd podczas ładowania wag ({type(e).__name__}): {e}")
            return 0

    def set_dropout(self, p):
        self.p = p
        for module in self.projection:
            if isinstance(module, nn.Dropout1d):
                module.p = p

    def estimate_uncertainty(self, x, steps=10):
        self.eval()
        
        # Aktywacja warstw Dropout dla Monte Carlo Dropout pomimo trybu eval()
        for m in self.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()
                
        outputs = []
        for _ in range(steps):
            with torch.no_grad():
                logits = self.forward(x)
                outputs.append(torch.softmax(logits[0], dim=-1))

        variance = torch.stack(outputs).var(dim=0)
        return variance.mean(dim=-1)

    @staticmethod
    def get_uncertainty_zones(log_probs, margin_threshold=0.2, conf_threshold=0.75, temperature=1.5):
        """ Analizuje prawdopodobieństwa z użyciem skalowania temperaturą, co skutecznie obniża pewność siebie sieci. """
        
        # Log_probs dzielone przez temperaturę > 1.0 wygładzają rozkład
        probs = torch.softmax(log_probs / temperature, dim=-1).squeeze(1)
        
        top2_probs, _ = torch.topk(probs, k=2, dim=-1)

        margins = top2_probs[:, 0] - top2_probs[:, 1]
        max_conf = top2_probs[:, 0]

        # Oflagowanie niepewności na bazie wygładzonych, bardziej realistycznych prawdopodobieństw
        uncertain_mask = (margins < margin_threshold) | (max_conf < conf_threshold)

        # Pomijamy blanki
        char_indices = torch.argmax(probs, dim=-1)
        final_mask = uncertain_mask & (char_indices != 0)

        return torch.where(final_mask)[0].tolist()
     

class AdvancedHTRAugmentor:
    """ Augmentacje symulujące rzeczywisty ruch ręki przy pisaniu. """
    @staticmethod
    def ink_bleeding(image, **kwargs):
        """ Wykorzystuje ważoną dylatację i rozmycie Gaussa, uodparniając model na zmienną wilgotność papieru. """
        # Zabezpieczenie przed błędem wymiarów OpenCV dla obrazów
        is_expanded = False

        # Sprawdzenie czy obraz jest w skali szarości i ma 3 wymiary (H, W, 1)
        if image.ndim == 3 and image.shape[2] == 1:
            image = np.squeeze(image, axis=2)
            is_expanded = True

        # Losowy współczynnik dylatacji, aby symulować różne poziomy wilgotności papieru
        strength = random.uniform(0.1, 0.25)
        kernel_size = 3
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        dilated = cv.dilate(image, kernel, iterations=1)
        bleeded = cv.addWeighted(image, 1 - strength, dilated, strength, 0)

        # Używamy kernela o rozmiarze 3, aby zachować krawędzie liter i nie rozmywać ich nadmiernie
        k_size = 3
        blurred = cv.medianBlur(bleeded, k_size)
        
        # Przywrócenie wymiaru (H, W, 1) jeśli był obecny
        if is_expanded:
            blurred = np.expand_dims(blurred, axis=2)
            
        return blurred

    @staticmethod
    def variable_stroke(img, **kwargs):
        """ Symuluje zmienny nacisk narzędzia piszącego bez niszczenia antyaliasingu. """
        if img is None or img.size == 0: 
            return img
        
        if img.ndim == 3: 
            img = img[:, :, 0]
            
        # Obraz ma już czarne tło i biały tekst
        kernel = np.ones((2, 2), np.uint8)
        
        if random.random() > 0.5:
            # Dylatacja jasnych pikseli = grubszy tekst
            return cv.dilate(img, kernel, iterations=1)
        else:
            # Erozja jasnych pikseli = cieńszy tekst (niedociśnięty długopis)
            return cv.erode(img, kernel, iterations=1)
    
    @staticmethod
    def phantom_elements(image, **kwargs):
        """ Wymusza na sieci wizualnej ignorowanie szumu z sąsiadujących wierszy. """
        if image is None or image.size == 0:
            return image

        h, w = image.shape[:2]
        phantom_h = int(h * 0.15)
        if phantom_h < 2:
            return image

        phantom = np.zeros((phantom_h, w), dtype=np.uint8)
        for _ in range(random.randint(1, 2)):
            x = random.randint(0, max(0, w - 30))
            cv.ellipse(phantom, (x, phantom_h), (random.randint(5, 12), 4), 
                       random.randint(0, 30), 0, 360, (255), -1)

        actual_ph = min(phantom_h, h)

        if image.ndim == 3:
            # Jeśli mamy 3 wymiary (H, W, C), operujemy na kanale 0
            if random.random() > 0.5:
                image[:actual_ph, :, 0] = cv.bitwise_or(image[:actual_ph, :, 0], phantom[:actual_ph, :])
            else:
                image[-actual_ph:, :, 0] = cv.bitwise_or(image[-actual_ph:, :, 0], np.flipud(phantom[:actual_ph, :]))
        else:
            # Jeśli mamy 2 wymiary (H, W)
            if random.random() > 0.5:
                image[:actual_ph, :] = cv.bitwise_or(image[:actual_ph, :], phantom[:actual_ph, :])
            else:
                image[-actual_ph:, :] = cv.bitwise_or(image[-actual_ph:, :], np.flipud(phantom[:actual_ph, :]))
            
        return image


class IAMWordDataset(Dataset):
    """ Moduł ładujący zbiór IAM Words ze wsparciem dla dynamicznego skalowania z zachowaniem proporcji.
        Wszystkie dane (obrazy i etykiety) są dekodowane i wczytywane bezpośrednio do pamięci RAM
        podczas inicjalizacji obiektu, co drastycznie przyspiesza proces treningu kosztem pamięci operacyjnej. """
    def __init__(self, h5_path, transform, char_list, name="Główny", split='train'):
        self.h5_path = h5_path
        self.transform = transform
        self.dictionary = set(char_list)
        self.name = name
        self.split = split
        self.IMAGE_HEIGHT = 64
        self.valid_indices = []
        self.valid_labels = []
        self.h5_file = None
        self.images_group_path = 'images'

        with h5py.File(self.h5_path, 'r') as f:
            # Sprawdzamy czy plik ma strukturę /train/ i /val/
            if self.split in f:
                # Plik ma strukturę, używamy dedykowanych grup
                target_group = f[self.split]
                labels = target_group['labels'][:]
                self.images_group_path = f"{self.split}/images"
                indices = range(len(labels)) # Używamy indeksów bezpośrednio z grupy
                tqdm.write(f"[{now()}] Wykryto strukturę H5. Używam grupy: {self.split}")
            else:
                # Plik jest płaski, musimy dzielić sami
                labels = f['labels'][:]
                total = len(labels)
                np.random.seed(42)
                indices = np.random.permutation(total)
                train_cutoff = int(0.9 * total)
                indices = indices[:train_cutoff] if self.split == 'train' else indices[train_cutoff:]
                tqdm.write(f"[{now()}] Plik płaski. Stosuję manualny split.")

            # Filtracja
            for i in indices:
                lbl = labels[i]
                text = lbl.decode('utf-8') if isinstance(lbl, bytes) else str(lbl)
                text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text).strip()
                
                # Czyszczenie sufiksów IAM
                text = re.sub(r'_\d+$', '', text) 
                text = re.sub(r'-\d+$', '', text)
                
                if text and all(c in self.dictionary for c in text):
                    self.valid_indices.append(i)
                    self.valid_labels.append(text)

        self.dataset_len = len(self.valid_indices)
        tqdm.write(f"[{now()}] Zainicjalizowano {self.name}: {self.dataset_len} próbek.")

    def __getstate__(self):
        """ Zabezpiecza przed kopiowaniem uchwytu HDF5 przy uruchamianiu nowych workerów. """
        state = self.__dict__.copy()
        if 'h5_file' in state:
            state['h5_file'] = None
        return state
        
    def __getitem__(self, idx):
        h5_idx = self.valid_indices[idx]
        label = self.valid_labels[idx]
        
        img = self._load_single_h5_image(h5_idx)
        
        if img is None or img.ndim < 2 or img.size == 0:
            fallback_w = max(32, len(label) * 12)
            return torch.zeros((1, self.IMAGE_HEIGHT, fallback_w)), label

        # Polaryzacja dla IAM: biały tekst na czarnym tle
        if np.mean(img) > 127:
            img = cv.bitwise_not(img)

        # Czyszczenie
        _, thresh = cv.threshold(img, 30, 255, cv.THRESH_BINARY)

        # Kadrowanie
        coords = cv.findNonZero(thresh)
        if coords is not None and coords.shape[0] > 0:
            x, y, w_bbox, h_bbox = cv.boundingRect(coords)
            img = img[y:y+h_bbox, x:x+w_bbox]

        # Skalowanie z zachowaniem naturalnych proporcji obrazu
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            fallback_w = max(32, len(label) * 12)
            return torch.zeros((1, self.IMAGE_HEIGHT, fallback_w)), label
            
        scale = self.IMAGE_HEIGHT / max(1, h)
        new_w = max(16, int(w * scale)) 
        img = cv.resize(img, (new_w, self.IMAGE_HEIGHT), interpolation=cv.INTER_AREA)

        # Transformacje
        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)
            
        augmented = self.transform(image=img)
        return augmented['image'], label
        
    def get_text(self, idx):
        """ Zwraca tekst dla danego indeksu. """
        # Dla zbioru IAM
        if hasattr(self, 'valid_labels'):
             return self.valid_labels[idx]

        # Jeśli nie wiemy co to za zbiór, zwracamy pusty ciąg, by nie wywalać błędu
        return ""
    
    def _get_h5_file(self):
        # Otwieramy plik tylko, jeśli jeszcze nie jest otwarty w tym konkretnym rdzeniu procesora
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r')
        return self.h5_file

    def _load_single_h5_image(self, h5_idx):
        f = self._get_h5_file()
        data = f[self.images_group_path][h5_idx]
        nparr = np.frombuffer(data, np.uint8)
        img = cv.imdecode(nparr, cv.IMREAD_GRAYSCALE)
    
        if img is None:
            return np.zeros((64, 64), dtype=np.uint8)
        return img

    def __del__(self):
        try:
            if hasattr(self, 'h5_file') and self.h5_file is not None:
                self.h5_file.close()
        except:
            pass # Ignorujemy błędy przy zamykaniu, jeśli obiekt już nie istnieje

    def __len__(self):
        return self.dataset_len


class HTREncoder:
    """ Słownik i dekoder HTR. Obsługuje CTC Blank, Spacje, Entropię Shannona oraz Beam Search z LM. """
    def __init__(self, char_list: List[str]):
        # Wymuszamy, aby '[blank]' był zawsze pod indeksem 0, a pozostałe 92 znaki zachowały swoje indeksy
        self.char_list = ['[blank]'] + [c for c in char_list if c != '[blank]']

        self.char_to_num = {c: i for i, c in enumerate(self.char_list)}
        self.num_to_char = {i: c for i, c in enumerate(self.char_list)}

        # Domyślny, ale modyfikowalny próg odcięcia
        self.blank_threshold = 0.25

    def get_num_classes(self) -> int:
        return len(self.char_list)

    def labels_to_text(self, indices: Union[List[int], np.ndarray]) -> str:
        """ Konwertuje listę indeksów na tekst, czyszcząc techniczne nazwy znaków. """
        res = []
        for idx in indices:
            idx_int = int(idx)
            if idx_int != 0:  # 0 to [blank], ignorujemy w tekście końcowym
                char_raw = self.num_to_char.get(idx_int, '')
                res.append(self.clean_char(char_raw))
        return "".join(res)

    @staticmethod
    def clean_char(char_raw: str) -> str:
        """ Zamienia techniczne nazwy znaków (np. 'dot') na symbole ('.'). """
        mapping = {
            "question": "?", "dot": ".", "comma": ",",
            "exclamation": "!", "dash": "-", "slash": "/",
            "doublequote": '"', "apostrophe": "'"
        }
        return mapping.get(str(char_raw).lower(), char_raw)

    @staticmethod
    def calculate_uncertainty(logits: torch.Tensor, temperature: float = 2.0) -> float:
        """ Oblicza średnią entropię Shannona dla sekwencji wykorzystując Temperature Scaling. """
        scaled_logits = logits / temperature
        log_probs = torch.log_softmax(scaled_logits, dim=-1)
        probs = torch.exp(log_probs)

        # Entropia Shannona
        entropy = -torch.sum(probs * (log_probs / math.log(2)), dim=-1)
        return torch.mean(entropy).item()

    def decode_greedy(self, log_probs: torch.Tensor) -> Tuple[List[str], List[float]]:
        """ Dekodowanie zachłanne z ekstrakcją entropii i bez przesunięć indeksów. """
        if log_probs.dim() == 3:
            if log_probs.shape[0] > log_probs.shape[1] or log_probs.shape[1] == 1:
                log_probs = log_probs.permute(1, 0, 2)

        probs = torch.softmax(log_probs, dim=-1)
        max_probs, preds_indices = torch.max(probs, dim=-1)
        
        # Użycie skalibrowanego progu
        preds_indices[max_probs < self.blank_threshold] = 0

        preds_raw = preds_indices.cpu().numpy()

        decoded_list = []
        uncertainty_list = []

        for i in range(preds_raw.shape[0]):
            row = preds_raw[i]
            collapsed_indices = []
            last_idx = -1

            for idx in row:
                if idx != 0 and idx != last_idx:
                    collapsed_indices.append(idx)
                last_idx = idx

            text = self.labels_to_text(collapsed_indices)
            uncertainty = self.calculate_uncertainty(log_probs[i])

            decoded_list.append(text)
            uncertainty_list.append(uncertainty)

        return decoded_list, uncertainty_list

    def decode_beam_search(self, log_probs: torch.Tensor, lm_decoder, beam_width: int = 64, temperature: float = 1.0) -> List[str]:
        """ Zoptymalizowane dekodowanie Beam Search z hybrydowym mechanizmem Visual Veto. """
        if log_probs.dim() == 3:
            if log_probs.shape[0] < log_probs.shape[1] or log_probs.shape[0] == 1:
                log_probs = log_probs.permute(1, 0, 2)

        scaled_log_probs = log_probs.clone() / temperature

        probs = torch.softmax(scaled_log_probs, dim=-1).permute(1, 0, 2).cpu().numpy()
        decoded_texts = []

        for i in range(probs.shape[0]):
            text_lm = lm_decoder.decode(probs[i], beam_width=beam_width).strip()

            raw_indices = np.argmax(probs[i], axis=-1)
            max_p = np.max(probs[i], axis=-1)
            
            # Użycie skalibrowanego progu dla Visual Veto
            raw_indices[max_p < self.blank_threshold] = 0
            
            text_raw = self.decode(raw_indices)

            if not text_raw:
                decoded_texts.append(text_lm if text_lm else "")
                continue

            dist = edit_distance(text_raw, text_lm)
            norm_dist = dist / max(len(text_raw), 1)

            # Detekcja bełkotu - zliczanie nienaturalnych dużych liter w środku słowa
            gibberish_penalty = sum(1 for c in text_raw[1:] if c.isupper())

            last_char_raw = text_raw[-1] if text_raw else ''
            
            # LOGIKA VISUAL VETO
            if last_char_raw in ".,!?:;()-\"'/" and not text_lm.endswith(last_char_raw):
                final_word = text_raw
            elif norm_dist > 0.55 and gibberish_penalty == 0:
                final_word = text_raw
            else:
                final_word = text_lm if text_lm else text_raw

            decoded_texts.append(final_word)

        return decoded_texts

    def encode_text(self, text_list: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Zamienia listę tekstów na tensor indeksów i długości (Zsynchronizowane z CTCLoss). """
        targets = []
        lengths = []
        for text in text_list:
            indices = [self.char_to_num[c] for c in text if c in self.char_to_num]
            targets.extend(indices)
            lengths.append(len(indices))
        return torch.tensor(targets, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)

    def decode(self, idx_seq: Union[List[int], torch.Tensor]) -> str:
        """ Dekodowanie pojedynczego wektora indeksów (Greedy Fallback). """
        if isinstance(idx_seq, torch.Tensor):
            idx_seq = idx_seq.tolist()

        collapsed = []
        last = -1
        for i in idx_seq:
            if i != 0 and i != last:
                collapsed.append(i)
            last = i
        return self.labels_to_text(collapsed)


def seed_everything(seed=3407, deterministic=True):
    """ Zamraża losowość w całym środowisku. Gwarantuje pełną powtarzalność wyników i determinizm obliczeń. """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Zapewnia determinizm (może być trochę wolniejsze)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
        tqdm.write(f"[{now()}] Włączono tryb deterministyczny (wolniejszy, ale w pełni reprodukowalny).")
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        tqdm.write(f"[{now()}] Stałe seedy, ale cuDNN może używać niedeterministycznych algorytmów).")


def seed_worker(worker_id):
    """ Zapewnia unikalną, lecz powtarzalną losowość dla każdego wątku DataLoader. """
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def get_augmentations(phase):
    """ Przekazuje do CRNN augmentacje odpowiednie dla danego etapu uczenia. """
    if phase == "main":
        return alb.Compose([
            alb.ShiftScaleRotate(
                shift_limit=0.04, 
                scale_limit=0.05,
                rotate_limit=0,
                p=0.4,
                border_mode=cv.BORDER_CONSTANT,
                value=0 
            ),

            alb.OneOf([
                alb.GaussNoise(var_limit=(10.0, 30.0), p=1.0),
                alb.MultiplicativeNoise(multiplier=(0.95, 1.05), p=1.0),
            ], p=0.2),

            alb.OneOf([
                alb.Lambda(image=AdvancedHTRAugmentor.variable_stroke, p=1.0),
                alb.Lambda(image=AdvancedHTRAugmentor.ink_bleeding, p=1.0),
            ], p=0.25),

            alb.Lambda(image=AdvancedHTRAugmentor.phantom_elements, p=0.15),

            # Lekkie transformacje geometryczne
            alb.OneOf([
                alb.Rotate(limit=2, p=1.0, border_mode=cv.BORDER_CONSTANT, value=0), # Tylko 2 stopnie (lekkie krzywe ułożenie kartki)
                alb.Perspective(scale=(0.01, 0.02), p=1.0, pad_mode=cv.BORDER_CONSTANT, pad_val=0), # Minimalna perspektywa
                alb.GridDistortion(num_steps=4, distort_limit=0.02, p=1.0, border_mode=cv.BORDER_CONSTANT, value=0), # 2%, żeby nie niszczyć topologii liter i nie zlepiać znaków
            ], p=0.2),
            
            # OneOf dla ciężkiej geometrii
            alb.OneOf([
                alb.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0, border_mode=cv.BORDER_CONSTANT, value=0), # Pisanie na pognieconej kartce papieru
                alb.OpticalDistortion(distort_limit=0.2, shift_limit=0.1, p=1.0, border_mode=cv.BORDER_CONSTANT, value=0), # Wady skanera
            ], p=0.3),

            # Mniejsze dziury chronią krótkie wyrazy i znaki interpunkcyjne przed całkowitym zniknięciem
            alb.OneOf([
                alb.CoarseDropout(
                    max_holes=2, max_height=4, max_width=4,
                    min_holes=1, min_height=2, min_width=2,
                    fill_value=0, p=1.0
                ),
                alb.CoarseDropout(
                    max_holes=2, max_height=5, max_width=5,
                    min_holes=1, min_height=2, min_width=2,
                    fill_value=0, p=1.0
                ),
            ], p=0.2),

            alb.Normalize(mean=IAM_MEAN, std=IAM_STD),
            ToTensorV2()
        ])

    elif phase == "fine_tune":
        return alb.Compose([
            alb.ShiftScaleRotate(
                shift_limit=0.02,
                scale_limit=0.02,
                rotate_limit=2,
                p=0.25,
                border_mode=cv.BORDER_CONSTANT,
                value=0
            ),

            alb.OneOf([
                alb.GaussNoise(var_limit=(5.0, 15.0), p=1.0),
                alb.GaussianBlur(blur_limit=(3, 3), p=1.0),
            ], p=0.1),

            alb.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.2),

            alb.Normalize(mean=IAM_MEAN, std=IAM_STD),
            ToTensorV2()
        ])
    return None


def collate_fn_dynamic(batch):
    """ Składa próbki w batch, stosując w pełni dynamiczny padding na poziomie wsadu 
        bez żadnych sztywnych, globalnych ograniczeń szerokości. """
    batch = [item for item in batch if item is not None]
    if len(batch) == 0: return None

    # Walidacja batcha i usuwanie spacji brzegowych
    valid_batch = []
    for item in batch:
        if torch.is_tensor(item[0]) and item[0].dim() == 3:
            label_clean = str(item[1]).strip()
            if label_clean and ' ' not in label_clean: 
                new_item = list(item)
                new_item[1] = label_clean
                valid_batch.append(tuple(new_item))
                
    if not valid_batch: return None

    imgs = [item[0] for item in valid_batch]
    labels = [item[1] for item in valid_batch]
    categories = [item[2] if len(item) > 2 else 'short' for item in valid_batch]
    extras = list(zip(*[item[3:] for item in valid_batch])) if any(len(item) > 3 for item in valid_batch) else []

    # Obliczamy wartość tła do paddingu na podstawie globalnych statystyk nowej normalizacji
    bg_val = (0.0 - float(IAM_MEAN[0])) / float(IAM_STD[0])
    side_pad = 16

    # Przetwarzamy obrazy pod kątem fizycznych wymagań sieci i CTC Loss
    processed_imgs = []
    original_widths = []
    for img, label in zip(imgs, labels):
        # Dodajemy symetryczne marginesy boczne, aby skrajne znaki nie dotykały krawędzi tensora
        img_padded_sides = torch.nn.functional.pad(img, (side_pad, side_pad), value=bg_val)
        current_w = int(img_padded_sides.shape[-1])
        original_widths.append(current_w)

        min_w_needed = len(label) * 12 + 2 * side_pad

        if current_w < min_w_needed:
            pad_right = min_w_needed - current_w
            img_padded_sides = torch.nn.functional.pad(img_padded_sides, (0, pad_right), value=bg_val)
            current_w = min_w_needed

        processed_imgs.append(img_padded_sides)

    # Szukamy najszerszego słowa w tym konkretnym batchu
    batch_max_w = max(int(img.shape[-1]) for img in processed_imgs)

    """ Zapisujemy informacje o oryginalnej szerokości przed nałożeniem paddingu. Dzięki temu funkcja CTC Loss wie,
        w którym dokładnie miejscu kończy się rzeczywisty tekst, a zaczyna pusta przestrzeń, co zapobiega zdominowaniu modelu przez spacje. """
    padded_imgs = []
    for img in processed_imgs:
        curr_w = int(img.shape[-1])
        pad_right = batch_max_w - curr_w

        if pad_right > 0:
            padded_img = torch.nn.functional.pad(img, (0, pad_right), value=bg_val)
        else:
            padded_img = img
        padded_imgs.append(padded_img)

    padded = torch.stack(padded_imgs)

    if extras:
        return padded, labels, categories, original_widths, *[list(field) for field in extras]
    
    return padded, labels, categories, original_widths


def inter_class_separation_loss(features, labels, margin=0.5):
    """ Inter-Class Separation Loss — wymusza minimalny odstęp między klasami.
        Dla HCR jest lepsze niż triplet loss, bo:
        1. Nie wymaga miningu tripletów
        2. Globalnie odsuwa wszystkie klasy od siebie
        3. Jest szybsze w treningu. """
    device = features.device
    unique_labels = labels.unique()
    n_classes = len(unique_labels)
    
    if n_classes < 2:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Mapowanie etykiet na zakres [0, n_classes-1]
    label_map = (labels.unsqueeze(1) == unique_labels).float()
    mapped_labels = label_map.argmax(dim=1)
    
    # Obliczanie centrów
    counts = torch.bincount(mapped_labels, minlength=n_classes).to(features.dtype).view(-1, 1)
    
    # Inicjalizacja
    sum_features = torch.zeros(n_classes, features.size(1), dtype=features.dtype, device=device)
    sum_features.scatter_add_(0, mapped_labels.unsqueeze(1).expand(-1, features.size(1)), features)
    centers = sum_features / counts.clamp(min=1)

    # Rzutowanie na float32 przed cdist (unikamy błędów numerycznych dla bfloat16 w tej operacji)
    centers_fp32 = centers.float()
    distances = torch.cdist(centers_fp32, centers_fp32, p=2)

    # Penalty tylko dla par
    mask = torch.triu(torch.ones(n_classes, n_classes, device=device), diagonal=1).bool()
    close_pairs = distances[mask]

    return torch.relu(margin - close_pairs).mean()


def evaluate_loss_only(model, loader, device, encoder, use_tta=False, use_focal=False, focal_gamma=2.0):
    """ Szybka ewaluacja modelu z paskiem postępu. Oblicza surową, średnią stratę na całym zbiorze walidacyjnym. """
    model.eval()
    total_loss = 0.0
    batches = 0

    desc_str = "Walidacja (TTA)" if use_tta else "Walidacja"

    # Tworzymy szybki zbiór dozwolonych znaków, by filtrować w locie
    valid_vocab = set(encoder.char_to_num.keys())

    with tqdm(loader, desc=desc_str, leave=False, dynamic_ncols=True, colour='green') as pbar:
        with torch.no_grad():
            for batch in pbar:
                if batch is None:
                    continue

                try:
                    raw_images = batch[0]
                    raw_text_labels = batch[1]
                    raw_valid_widths = batch[3] if len(batch) > 3 else [raw_images.size(-1)] * raw_images.size(0)

                    # Ochrona przed uszkodzonymi (za małymi) obrazami
                    if raw_images.size(-1) < 4:  # Minimalna szerokość dla warstw konwolucyjnych
                        tqdm.write(f"[{now()}] Ostrzeżenie: Znaleziono obraz węższy niż 4 piksele. Pomijam.")
                        continue

                    # Usuwanie niedozwolonych znaków z etykiet i filtrowanie pustych próbek
                    valid_images = []
                    text_labels = []
                    valid_widths = []
                    for img, lbl, w in zip(raw_images, raw_text_labels, raw_valid_widths):
                        clean_lbl = "".join([c for c in str(lbl).strip() if c in valid_vocab])
                        if len(clean_lbl) == 0:
                            continue
                        valid_images.append(img)
                        text_labels.append(clean_lbl)
                        valid_widths.append(int(w))

                    # Jeśli wszystkie napisy w batchu okazały się pustymi po wyczyszczeniu, pomijamy paczkę
                    if not valid_images:
                        continue

                    images = torch.stack(valid_images).to(device)

                except RuntimeError as re:
                    if "out of memory" in str(re).lower():
                        tqdm.write(f"[{now()}] Krytyczny błąd VRAM: OOM podczas walidacji. Czyszczę cache i pomijam.")
                        if 'images' in locals():
                            del images
                        torch.cuda.empty_cache()
                    else:
                        tqdm.write(f"[{now()}] Błąd wykonania PyTorch: {re}")
                    continue
                except (IndexError, TypeError, AttributeError) as e:
                    tqdm.write(f"[{now()}] Błąd formatu danych w loaderze: {e}. Sprawdź 'collate_fn'.")
                    continue
                except Exception as e:
                    tqdm.write(f"[{now()}] Nieoczekiwany błąd ładowania ({type(e).__name__}): {e}")
                    continue

                # Przygotowanie danych dla CTC Loss
                targets, target_lengths = encoder.encode_text(text_labels)
                targets = targets.to(device)
                target_lengths = target_lengths.to(device)

                # Dekodowanie logitów i obliczanie logarytmów prawdopodobieństwa
                output = model(images)
                raw_logits = output[0] if isinstance(output, (tuple, list)) else output
                log_probs = torch.nn.functional.log_softmax(raw_logits.float(), dim=-1)

                # Permutacja wymiarów, jeśli log_probs ma nieoczekiwany kształt
                if log_probs.shape[0] == images.size(0) and log_probs.shape[1] > images.size(0):
                    log_probs = log_probs.permute(1, 0, 2)

                # Obliczanie długości sekwencji i batch_size
                T_dim = log_probs.size(0)
                batch_size = images.size(0)

                # Zbyt długi tekst w stosunku do szerokości obrazu
                if target_lengths.max() > T_dim:
                    del images, targets, target_lengths, log_probs
                    if 'output' in locals():
                        del output
                    if 'raw_logits' in locals():
                        del raw_logits
                    continue

                if valid_widths is not None:
                    input_lengths = torch.tensor(
                        [max(1, min((w + 1) // 2, T_dim)) for w in valid_widths],
                        dtype=torch.long,
                        device=device
                    )
                    input_lengths = torch.max(input_lengths, target_lengths)  # CTCLoss zginie, jeśli sequence length < target length
                    input_lengths = torch.clamp(input_lengths, max=T_dim)
                else:
                    input_lengths = torch.full(size=(batch_size,), fill_value=T_dim, dtype=torch.long, device=device)

                # Stała strata CTC do porównywania checkpointów
                loss = func.ctc_loss(
                    log_probs,
                    targets,
                    input_lengths,
                    target_lengths,
                    blank=0,
                    reduction='none',
                    zero_infinity=True,
                )

                loss_flat = loss.reshape(-1)
                finite_mask = torch.isfinite(loss_flat)
                if not finite_mask.any():
                    del images, targets, target_lengths, log_probs, input_lengths, loss, loss_flat, finite_mask
                    if 'output' in locals():
                        del output
                    if 'raw_logits' in locals():
                        del raw_logits
                    continue

                current_loss = float(loss_flat[finite_mask].mean().item())
                total_loss += current_loss
                batches += 1

                pbar.set_postfix({'batch_loss': f"{current_loss:.4f}"})

                del images, targets, target_lengths, log_probs, input_lengths, loss, loss_flat, finite_mask
                if 'output' in locals():
                    del output
                if 'raw_logits' in locals():
                    del raw_logits

        if batches == 0:
            return float('inf')

    return total_loss / batches


def evaluate_full_metrics(model, loader, device, encoder, decoder=None):
    """ Pełna ewaluacja CER/WER z podziałem na długość słów, język (EN/PL) oraz polskie znaki diakrytyczne. """
    model.eval()
    polish_diacritics = set("ĄĆĘŁŃÓŚŹŻąćęłńóśźż")

    def _empty_bucket():
        return {'dist': 0, 'chars': 0, 'words': 0, 'err_words': 0}

    def _finalize_bucket(bucket):
        cer = (bucket['dist'] / max(1, bucket['chars'])) * 100.0
        wer = (bucket['err_words'] / max(1, bucket['words'])) * 100.0
        return {
            **bucket,
            'cer': round(cer, 4),
            'wer': round(wer, 4),
        }

    def _detect_lang(ds):
        while isinstance(ds, Subset):
            ds = ds.dataset
        if isinstance(ds, PolishSyntheticDataset) or 'polish' in getattr(ds, 'name', '').lower():
            return 'polish'
        return 'english'

    stats = {
        'short': _empty_bucket(),
        'medium': _empty_bucket(),
        'long': _empty_bucket(),
    }
    overall_bucket = _empty_bucket()
    diacritic_bucket = _empty_bucket()
    lang_stats = {
        'english': {'overall': _empty_bucket(), 'short': _empty_bucket(), 'medium': _empty_bucket(), 'long': _empty_bucket()},
        'polish': {'overall': _empty_bucket(), 'short': _empty_bucket(), 'medium': _empty_bucket(), 'long': _empty_bucket()},
    }

    if isinstance(loader.dataset, ConcatDataset):
        eval_streams = [
            (
                _detect_lang(sub_ds),
                DataLoader(
                    sub_ds,
                    batch_size=loader.batch_size or 1,
                    shuffle=False,
                    collate_fn=loader.collate_fn,
                    num_workers=0,
                ),
            )
            for sub_ds in loader.dataset.datasets
        ]
    else:
        eval_streams = [(_detect_lang(loader.dataset), loader)]

    max_debug_samples = 50000
    valid_vocab = set(encoder.char_to_num.keys())
    last_debug_pairs = {}

    with torch.no_grad():
        for lang_key, sub_loader in eval_streams:
            evaluated_samples = 0
            for i, batch in enumerate(tqdm(sub_loader, desc=f"Ewaluacja [{lang_key.upper()}]", ncols=100)):
                if batch is None:
                    continue

                try:
                    images = batch[0].to(device)
                    raw_text_labels = batch[1]

                    text_labels = []
                    for lbl in raw_text_labels:
                        clean_lbl = "".join([c for c in str(lbl) if c in valid_vocab])
                        text_labels.append(clean_lbl)

                    if all(len(t) == 0 for t in text_labels):
                        del images
                        continue

                    if images.size(-1) < 4:
                        del images
                        continue

                    output = model(images)
                    raw_logits = output[0] if isinstance(output, (tuple, list)) else output
                    log_probs = torch.nn.functional.log_softmax(raw_logits.float(), dim=-1)

                    if log_probs.dim() == 3 and log_probs.shape[0] == images.size(0) and log_probs.shape[1] != images.size(0):
                        log_probs = log_probs.permute(1, 0, 2)

                    if decoder:
                        preds = encoder.decode_beam_search(log_probs, decoder)
                    else:
                        preds, _ = encoder.decode_greedy(log_probs)

                except RuntimeError as re:
                    if "out of memory" in str(re).lower():
                        tqdm.write(f"Ekstremalny obraz zablokował VRAM na batchu {i} ({lang_key}). Pomięcie.")
                        if 'images' in locals():
                            del images
                        if 'output' in locals():
                            del output
                        if 'raw_logits' in locals():
                            del raw_logits
                        if 'log_probs' in locals():
                            del log_probs
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise re

                batch_debug_set = False
                for gt_word, pred_word in zip(text_labels, preds):
                    gt_str = str(gt_word).strip()
                    pred_str = str(pred_word).strip()
                    if not gt_str:
                        continue

                    if not batch_debug_set:
                        last_debug_pairs[lang_key] = (gt_str, pred_str)
                        batch_debug_set = True

                    evaluated_samples += 1
                    length = len(gt_str)
                    cat = 'short' if length < 5 else ('medium' if length < 9 else 'long')
                    dist = edit_distance(gt_str, pred_str)
                    is_err = 1 if dist > 0 else 0

                    for bucket in (stats[cat], overall_bucket, lang_stats[lang_key]['overall'], lang_stats[lang_key][cat]):
                        bucket['chars'] += length
                        bucket['dist'] += dist
                        bucket['words'] += 1
                        bucket['err_words'] += is_err

                    if any(c in polish_diacritics for c in gt_str):
                        diacritic_bucket['chars'] += length
                        diacritic_bucket['dist'] += dist
                        diacritic_bucket['words'] += 1
                        diacritic_bucket['err_words'] += is_err

                if evaluated_samples >= max_debug_samples and lang_stats[lang_key]['long']['chars'] > 0:
                    curr_cer = (lang_stats[lang_key]['long']['dist'] / lang_stats[lang_key]['long']['chars']) * 100
                    if curr_cer > 95.0:
                        tqdm.write(f"CER ({lang_key}) zbliżone do 100% ({curr_cer:.2f}%). Przerywam wczesną ewaluację.")
                        break

                del images, output, raw_logits, log_probs
                if i % 50 == 0:
                    torch.cuda.empty_cache()

    for lang_key in ('english', 'polish'):
        l_overall = lang_stats[lang_key]['overall']
        if l_overall['words'] == 0:
            continue
        tqdm.write(f"\nRaport na słowach — {lang_key.upper()}")
        tqdm.write(f"{'KATEGORIA':>12} | {'CER [%]':>10} | {'WER [%]':>10} | {'PRÓBEK':>10}")
        for cat in ('short', 'medium', 'long', 'overall'):
            data = lang_stats[lang_key][cat]
            cer = (data['dist'] / max(1, data['chars'])) * 100
            wer = (data['err_words'] / max(1, data['words'])) * 100
            tqdm.write(f"{cat.upper():>12} | {cer:10.2f} | {wer:10.2f} | {data['words']:>10}")
        if lang_key in last_debug_pairs:
            tqdm.write(f"DEBUG [{lang_key.upper()}]: GT: {last_debug_pairs[lang_key][0]} | PRED: {last_debug_pairs[lang_key][1]}")

    if diacritic_bucket['words'] > 0:
        d_cer = (diacritic_bucket['dist'] / max(1, diacritic_bucket['chars'])) * 100
        d_wer = (diacritic_bucket['err_words'] / max(1, diacritic_bucket['words'])) * 100
        tqdm.write(f"\nPOLSKIE DIAKRYTYKI | CER: {d_cer:.2f}% | WER: {d_wer:.2f}% | PRÓBEK: {diacritic_bucket['words']}")

    tqdm.write("\nPełny raport łączny (EN + PL)")
    tqdm.write(f"{'KATEGORIA':>12} | {'CER [%]':>10} | {'WER [%]':>10} | {'PRÓBEK':>10}")
    for cat in ['short', 'medium', 'long']:
        data = stats[cat]
        cer = (data['dist'] / max(1, data['chars'])) * 100
        wer = (data['err_words'] / max(1, data['words'])) * 100
        tqdm.write(f"{cat.upper():>12} | {cer:10.2f} | {wer:10.2f} | {data['words']:>10}")

    stats['overall'] = _finalize_bucket(overall_bucket)
    stats['polish_diacritics'] = _finalize_bucket(diacritic_bucket)
    stats['by_language'] = {
        lang_key: {cat: _finalize_bucket(bucket) for cat, bucket in buckets.items()}
        for lang_key, buckets in lang_stats.items()
    }

    return stats


def train_one_epoch(model, loader, optimizer, scaler, device, encoder, cat_weights,
                    scheduler=None, use_contrastive=True, ema_model=None, writer=None, acc_steps=1,
                    epoch=0, use_focal=False, label_smoothing=0.0, focal_gamma=2.0,
                    center_criterion=None, optimizer_center=None, lambda_center=0.0, lambda_separation=0.0):
    """ Wykonuje jedną epokę treningową z uwzględnieniem dynamicznego balansowania klas.
        Logika Straty opiera się na dwóch filarach:
        1. Ważona Strata Fokalna — strata główna.
           Wylicza błąd dla każdego słowa indywidualnie. Błędy w długich słowach,
           które występują rzadziej w zbiorze danych, są dynamicznie skalowane w górę za pomocą
           odwrotności pierwiastka częstości. Zapobiega to ignorowaniu trudnych, długich sekwencji przez sieć.
        2. Contrastive Loss — strata pomocnicza.
           Regularyzuje przestrzeń cech z warstw rekurencyjnych. Zbliża do siebie wielowymiarowe reprezentacje
           takich samych słów (ucząc model ignorować styl pisma odręcznego) oraz oddala od siebie słowa o różnych znakach. """
    model.train()

    # Wyłączamy CNN, jeśli nie ma wymagań gradientowych (np. w trybie fine-tune RNN)
    if not any(p.requires_grad for p in model.cnn.parameters()):
        model.cnn.eval()

    # flatten_parameters wystarczy raz przed epoką
    model.rnn.flatten_parameters()

    # Uodparniamy model na pominięcia batchy z powodu OOM lub pustych danych
    total_loss = 0.0
    processed_batches = 0
    accum_count = 0
    acc_steps_int = max(1, int(acc_steps))
    use_amp = (scaler is not None) and (torch.device(device).type == 'cuda')
    amp_device = 'cuda' if use_amp else 'cpu'

    step_lrs_list = []
    step_moms_list = []

    if cat_weights is None:
        cat_weights = {'short': 1.0, 'medium': 1.5, 'long': 2.5}

    # Pobieramy liczbę jako czysty int
    total_batches = int(len(loader))

    with tqdm(loader, desc="Uczenie", leave=True, file=sys.stdout, dynamic_ncols=True) as loop:
        for i, batch in enumerate(loop):
            if batch is None: continue

            # Dynamiczny podgląd średniej straty wyłącznie po poprawnych batchach
            running_avg_loss = total_loss / max(1, processed_batches)
            loop.set_postfix({
                'Avg_Loss': f"{running_avg_loss:.3f}"
            })

            # Zapisywanie aktualnego Learning Rate i Momentum
            step_lrs_list.append(optimizer.param_groups[0]['lr'])
            current_mom = optimizer.param_groups[0].get('momentum', optimizer.param_groups[0].get('betas', (0.9, 0.999))[0])
            step_moms_list.append(current_mom)

            # Rozpakowanie surowych danych z batcha
            raw_images = batch[0]
            raw_text_labels = batch[1] if len(batch) > 1 else []
            raw_categories = batch[2] if len(batch) > 2 else ['short'] * len(raw_images)
            raw_valid_widths = batch[3] if len(batch) > 3 else [int(img.shape[-1]) for img in raw_images]

            # Dynamiczne wyliczanie kategorii oraz filtrowanie znaków spoza słownika
            valid_batch_data = []
            valid_widths_filtered = []
            targets_list = []
            target_lengths_list = []
            for img, lbl, cat, w in zip(raw_images, raw_text_labels, raw_categories, raw_valid_widths):
                lbl_clean = "".join(c for c in str(lbl).strip() if c in encoder.char_to_num)
                if not lbl_clean:
                    continue

                # Przypisywanie kategorii z evaluate_full_metrics
                if len(lbl_clean) < 5:
                    actual_cat = 'short'
                elif len(lbl_clean) < 9:
                    actual_cat = 'medium'
                else:
                    actual_cat = 'long'

                # Dodajemy tylko próbki z co najmniej jednym znakiem w słowniku i od razu kodujemy etykietę
                encoded = [encoder.char_to_num[c] for c in lbl_clean]

                # Zapisujemy obraz, czystą etykietę i kategorię do valid_batch_data oraz szerokość do valid_widths_filtered
                valid_batch_data.append((img, lbl_clean, actual_cat))
                valid_widths_filtered.append(int(w))

                # Doklejamy indeksy znaków do targets_list i długość sekwencji do target_lengths_list dla CTCLoss
                targets_list.extend(encoded)
                target_lengths_list.append(len(encoded))

            # Zabezpieczenie przed pustym batchem po filtracji słownika
            if not valid_batch_data:
                continue

            # Rekonstrukcja tensorów i list dla modeli i OHEM
            images = torch.stack([x[0] for x in valid_batch_data]).to(device)
            text_labels = [x[1] for x in valid_batch_data]
            categories = [x[2] for x in valid_batch_data]
            targets = torch.tensor(targets_list, dtype=torch.long, device=device)
            target_lengths = torch.tensor(target_lengths_list, dtype=torch.long, device=device)

            # Kodowanie etykiet na poziomie znaków dla CTC Loss
            targets_list = []
            target_lengths_list = []
            for t in text_labels:
                encoded = [encoder.char_to_num[c] for c in t if c in encoder.char_to_num]
                targets_list.extend(encoded)
                target_lengths_list.append(len(encoded))

            targets = torch.tensor(targets_list, dtype=torch.long, device=device)
            target_lengths = torch.tensor(target_lengths_list, dtype=torch.long, device=device)

            if images.size(0) == 0:
                continue

            # Forward pass z wykorzystaniem AMP
            with torch.amp.autocast(device_type=amp_device, enabled=use_amp, dtype=torch.bfloat16):
                # Pobieramy kontekst (cechy głębokie z RNN) za pomocą return_context
                output = model(images, return_context=use_contrastive)

            # Bezpieczne rozpakowanie uwzględniające typ wyjścia modelu
            if use_contrastive:
                if isinstance(output, (tuple, list)) and len(output) >= 2:
                    preds_half = output[0]

                    # Wyciągamy cechy i zmieniamy wymiar z [B, T, C] na [T, B, C]
                    frame_features = output[1].permute(1, 0, 2)
                else:
                    preds_half = output
                    frame_features = None
            else:
                preds_half = output
                frame_features = None

            # Float32 dla ochrony przed underflow, zapobiega eksplozji gradientów
            preds_fp32 = preds_half.float()

            # Przetworzone wyjście pod funkcje straty
            log_preds = torch.nn.functional.log_softmax(preds_fp32, dim=-1)

            T_dim = log_preds.size(0)

            # W trakcie treningu sieci zmniejszamy szerokość tylko raz, w 1 warstwie, żeby model widział wąskie znaki.
            valid_input_lengths = [
                max(1, min((w + 1) // 2, T_dim))
                for w in valid_widths_filtered
            ]

            # Obliczanie strat (czyste CTCLoss + opcjonalny maskowany label smoothing)
            input_lengths = torch.tensor(valid_input_lengths, dtype=torch.long, device=device)
            input_lengths = torch.max(input_lengths, target_lengths)
            input_lengths = torch.clamp(input_lengths, max=T_dim)

            batch_losses = torch.nn.functional.ctc_loss(
                log_preds, targets, input_lengths, target_lengths,
                blank=0, reduction='none', zero_infinity=True
            )

            # Jedna ścieżka label smoothing wykluczająca klatki paddingu
            if label_smoothing > 0.0:
                time_idx = torch.arange(T_dim, device=device).unsqueeze(1)
                valid_time_mask = time_idx < input_lengths.unsqueeze(0)
                uniform_sum = (-log_preds.mean(dim=-1)).masked_fill(~valid_time_mask, 0.0).sum(dim=0)
                uniform_penalty = uniform_sum / input_lengths.clamp(min=1).float()
                batch_losses = (1.0 - label_smoothing) * batch_losses + label_smoothing * uniform_penalty

            # Ważona redukcja straty per próbka z uwzględnieniem kategorii i polskich znaków diakrytycznych
            polish_diacritics = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
            sample_weights = torch.tensor(
                [
                    cat_weights["polish_diacritic"]
                    if ("polish_diacritic" in cat_weights and any(c in polish_diacritics for c in txt))
                    else cat_weights.get(cat, 1.0)
                    for txt, cat in zip(text_labels, categories)
                ],
                dtype=torch.float32,
                device=device,
            )
            weighted_losses = batch_losses * sample_weights
            del sample_weights
            loss = weighted_losses.mean()

            # Center Loss i Separation Loss na poziomie znaków
            if (center_criterion is not None and lambda_center > 0) or (lambda_separation > 0 and use_contrastive):
                
                # Odpinamy prawdopodobieństwa od grafu, by nie zakłócać głównego gradientu CTC
                probs = torch.exp(log_preds.detach()) 
                max_probs, preds_cls = torch.max(probs, dim=-1)
                
                # Szukamy klatek, w których model zidentyfikował znak
                valid_frames = (preds_cls != 0) & (max_probs > 0.6)
                
                if valid_frames.any() and frame_features is not None:
                    # Używamy głębokich cech (frame_features) zamiast surowych logitów
                    active_features = frame_features[valid_frames].float()
                    active_labels = preds_cls[valid_frames]

                    # Zabezpieczenie wymiarów: wyrównujemy liczbę kanałów do tego, czego oczekuje CenterLoss
                    if center_criterion is not None:
                        expected_dim = center_criterion.centers.size(1)
                        current_dim = active_features.size(1)
                        if current_dim < expected_dim:
                            active_features = torch.nn.functional.pad(active_features, (0, expected_dim - current_dim))
                        elif current_dim > expected_dim:
                            active_features = active_features[:, :expected_dim]

                    """ CENTER LOSS: Wymusza kompaktowość cech wewnątrz klasy. """
                    if center_criterion is not None and lambda_center > 0:
                        center_loss_value = center_criterion(active_features, active_labels)
                        loss += lambda_center * center_loss_value

                        if writer and (i % 100 == 0):
                            writer.add_scalar('Loss/Center', center_loss_value.item(), epoch * total_batches + i)

                    """ SEPARATION LOSS: Odpycha klastry różnych liter od siebie. """
                    if lambda_separation > 0 and use_contrastive:
                        separation_loss = inter_class_separation_loss(active_features, active_labels, margin=0.5)
                        loss += lambda_separation * separation_loss

                        if writer and (i % 100 == 0):
                            writer.add_scalar('Loss/Separation', separation_loss.item(), epoch * total_batches + i)

            # Pomijamy nieskonczoność
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                if center_criterion is not None and optimizer_center is not None:
                    optimizer_center.zero_grad(set_to_none=True)
                accum_count = 0

                loop.set_postfix({'Loss': "NaN w Aux!"})
                continue

            # Wsteczna propagacja
            loss_to_step = loss / acc_steps_int
            loss_to_step.backward()
            accum_count += 1

            # Optymalizacja po zebraniu pełnego okna poprawnych batchy
            if accum_count >= acc_steps_int:
                # Ucinamy gradienty do 5, żeby nie rosły w nieskończoność
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                # Update center loss centers (separacja)
                if center_criterion is not None and optimizer_center is not None and lambda_center > 0:
                    optimizer_center.step()
                    optimizer_center.zero_grad(set_to_none=True)

                if ema_model:
                    ema_model.update_parameters(model)
                if scheduler is not None:
                    scheduler.step()
                accum_count = 0

            total_loss += loss.item()
            processed_batches += 1
            loop.set_postfix({'Loss': f"{loss.item():.3f}"})

            # Logowanie do TensorBoard co 50 batchy
            if writer and (i % 50 == 0):
                writer.add_scalar('Loss/Train_Batch', loss.item(), epoch * total_batches + i)
                writer.flush()

            # Usuwamy duże tensory, które nie są już potrzebne w tej iteracji (sekcja czyszczenia pamięci)
            del images, targets, target_lengths, output, preds_fp32, log_preds, batch_losses, weighted_losses

            # Usuwamy zmienne pomocnicze, jeśli istnieją, aby zwolnić pamięć VRAM
            if 'frame_features' in locals(): del frame_features
            if 'embeddings' in locals(): del embeddings
            if 'pooled_features' in locals(): del pooled_features
            if 'char_labels' in locals(): del char_labels

    # Domknięcie niepełnego okna akumulacji na końcu epoki
    if accum_count > 0:
        grad_scale = acc_steps_int / accum_count
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(grad_scale)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if center_criterion is not None and optimizer_center is not None and lambda_center > 0:
            for p in center_criterion.parameters():
                if p.grad is not None:
                    p.grad.mul_(grad_scale)
            optimizer_center.step()
            optimizer_center.zero_grad(set_to_none=True)

        if ema_model:
            ema_model.update_parameters(model)
        if scheduler is not None:
            scheduler.step()
        accum_count = 0

    if processed_batches == 0:
        tqdm.write(f"[{now()}] Brak poprawnych batchy w epoce {epoch}.")
        return 0.0, step_lrs_list, step_moms_list

    return total_loss / processed_batches, step_lrs_list, step_moms_list


class CenterLoss(nn.Module):
    """ Center Loss - minimalizuje wariancję wewnątrzklasową. 
        Przyciąga wektory cech głębokich do wspólnych, wyuczalnych środków dla każdej klasy. """
    def __init__(self, num_classes=93, feat_dim=128, device=torch.device('cuda')):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.device = device
        
        # Inicjalizacja centroidów jako wyuczalnych parametrów
        self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim).to(self.device))

    def forward(self, x, labels):
        # Centra muszą mieć ten sam dtype
        centers = self.centers.to(x.dtype)
        batch_size = x.size(0)
        
        # Obliczanie odległości euklidesowej między cechami a centroidami
        distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                  torch.pow(centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes, batch_size).t()
        distmat = distmat - 2.0 * torch.matmul(x, centers.t())

        # Wyciąganie odległości tylko dla poprawnych klas
        classes = torch.arange(self.num_classes).long().to(self.device)
        labels_expand = labels.unsqueeze(1).expand(batch_size, self.num_classes)
        mask = labels_expand.eq(classes.expand(batch_size, self.num_classes))

        dist = distmat * mask.float()
        
        # Sumowanie i uśrednianie straty
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size
        return loss


def plot_scheduler(lrs, moms, filename="scheduler_plot.png"):
    """ Wykres rzeczywistej stopy uczenia i momentum po zakończeniu fazy treningu. """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))

    # Oś główna dla Stopy uczenia
    ax1 = plt.gca()
    ax1.plot(lrs, label='Stopa uczenia (LR)', color='blue')
    ax1.set_xlabel("Kroki (Batche)")
    ax1.set_ylabel("Stopa uczenia", color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')

    # Druga oś Y dla Momentum (zupełnie inny zakres wartości)
    if moms and len(moms) == len(lrs):
        ax2 = ax1.twinx()
        ax2.plot(moms, label='Beta1 (Momentum)', color='orange')
        ax2.set_ylabel('Momentum', color='orange')
        ax2.tick_params(axis='y', labelcolor='orange')

    plt.title("Rzeczywisty przebieg OneCycleLR podczas treningu")
    plt.tight_layout()

    save_path = os.path.join(VISUAL_DEBUG_DIR, filename)
    plt.savefig(save_path)
    plt.close()
    tqdm.write(f"[{time.strftime('%H:%M:%S')}] Rzeczywisty wykres schedulera zapisany: {save_path}")


def visualize_attention_map(model, image_tensor, save_path):
    """ Wizualizuje, na których częściach obrazu skupia się mechanizm uwagi. """
    import matplotlib.pyplot as plt

    model.eval()
    with torch.no_grad():
        # Przejście przez backbone aż do bloku CRAM (teraz mamy 9 warstw przed nim)
        features = image_tensor.to(DEVICE)
        for i in range(9): 
            features = model.cnn[i](features)
        
        # Wyciągnięcie CRAMBlock (który jest pod indeksem 9)
        cram_block = model.cnn[9]
        
        # Najpierw musimy przepuścić cechy przez pierwszą część CRAM, aby dostać x
        x = cram_block.prelu_main(cram_block.bn1(cram_block.conv1(features)))
        
        # Obliczenie maski Spatial Attention
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        sa_in = torch.cat([max_out, avg_out], dim=1)
        weights = cram_block.sa(sa_in) # To jest mapa uwagi przestrzennej

    # Konwersja i wizualizacja
    weights_np = weights.squeeze().cpu().numpy()
    original_img = image_tensor.squeeze().cpu().numpy()
    weights_resized = cv.resize(weights_np, (original_img.shape[1], original_img.shape[0]))

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(original_img, cmap='gray')
    plt.title("Obraz wejściowy")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(original_img, cmap='gray', alpha=0.5)
    plt.imshow(weights_resized, cmap='jet', alpha=0.5)
    plt.title("Mapa Uwagi (Gdzie patrzy sieć)")
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)


def get_preds(lp):
    """Pomocnicza funkcja dekodująca prawdopodobieństwa z modelu CRNN."""
    # Całkowite odcięcie tensora od grafu obliczeniowego i wymuszenie float32, żeby uniknąć not supported dtype w dalszych operacjach numpy
    lp_safe = lp.detach().float()
    
    # Wyjście ResNetCRNN to surowe logity, rozpatrywane przez softmax w celu uzyskania prawdopodobieństw
    p = torch.softmax(lp_safe, dim=-1).permute(1, 0, 2)
    indices = torch.argmax(p, dim=-1).cpu().numpy()
    top2, _ = torch.topk(p, k=2, dim=-1)

    # Rzutowanie każdego elementu z osobna
    m = (top2[:, :, 0] - top2[:, :, 1]).cpu().numpy()
    c = top2[:, :, 0].cpu().numpy()
    p_np = p.cpu().numpy()

    return p_np, indices, m, c
    

def get_safe_char_name(c):
    """ W Windows nie można używać niektórych znaków jako nazw folderów. """
    forbidden_mapping = {
        '.': 'sym_46',
        ',': 'sym_44',
        ':': 'sym_58',
        ';': 'sym_59',
        '?': 'sym_63',
        '!': 'sym_33',
        "'": 'sym_39',
        '"': 'sym_34',
        '(': 'sym_40',
        ')': 'sym_41',
        '-': 'sym_45',
        '/': 'sym_47',
        ' ': 'space'
    }

    if c in forbidden_mapping:
        return forbidden_mapping[c]

    if c.isupper():
        return f"{c}_cap"

    return c


def _save_ctc_slice(img_stn, windowed_ctx, crnn_probs_vec, char_gt, category, pred_char, x_left, x_right, output_root, curriculum_agent, is_pure_mode=False):
    """Wycina znak z obrazu STN, wzmacnia kontrast i zapisuje parę .png + .npz dla CapsNet."""
    h, w = img_stn.shape
    start_x, end_x = max(0, int(x_left)), min(w, int(x_right))
    if end_x - start_x < 5:
        return False

    def _to_np(x):
        if x is None:
            return None
        if torch.is_tensor(x):
            x = x.detach()
            if x.dtype == torch.bfloat16:
                x = x.float()
            x = x.cpu().numpy()
        else:
            x = np.asarray(x)
        return x if (x.size > 0 and x.dtype.kind in "fiu") else None

    ctx_np, probs_np = _to_np(windowed_ctx), _to_np(crnn_probs_vec)
    if ctx_np is None or probs_np is None:
        return False

    roi = img_stn[:, start_x:end_x].copy()
    roi_w = roi.shape[1]
    _, thresh = cv.threshold(cv.GaussianBlur(roi, (3, 3), 0), 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

    clean = thresh.copy()
    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(thresh, connectivity=8)
    for lbl in range(1, num_labels):
        left, cw = stats[lbl, cv.CC_STAT_LEFT], stats[lbl, cv.CC_STAT_WIDTH]
        cx = centroids[lbl][0]
        if (left == 0 or left + cw >= roi_w) and cw <= max(2, int(roi_w * 0.20)) and (cx < roi_w * 0.15 or cx > roi_w * 0.85):
            clean[labels == lbl] = 0

    if cv.countNonZero(clean) <= 3:
        clean = thresh
    else:
        roi[(thresh > 0) & (clean == 0)] = 255

    coords = cv.findNonZero(clean)
    if coords is not None and len(coords) > 3:
        bx, by, bw, bh = cv.boundingRect(coords)
        if bw > 2 and bh > 2:
            roi = roi[max(0, by - 3):min(h, by + bh + 3), max(0, bx - 3):min(roi_w, bx + bw + 3)]

    if roi.shape[0] < 2 or roi.shape[1] < 2:
        return False

    rh, rw = roi.shape
    scale = 48.0 / max(rh, rw, 1)
    if char_gt in {'.', ',', "'", '-', ':', ';', '"'}:
        scale = min(scale, 1.5)
    nrw, nrh = max(1, int(rw * scale)), max(1, int(rh * scale))

    try:
        interp = cv.INTER_AREA if scale < 1.0 else cv.INTER_LINEAR
        resized = cv.resize(roi, (nrw, nrh), interpolation=interp)[:64, :64]
        nrh, nrw = resized.shape

        ink = 255.0 - resized.astype(np.float32)
        ink[ink < 12.0] = 0.0
        active = ink[ink > 0.0]
        if active.size > 0:
            p85 = float(np.percentile(active, 85))
            if p85 > 10.0:
                ink = np.power(np.clip(ink / p85, 0.0, 1.0), 0.72) * 245.0
            if scale < 0.85 or (active.size / max(1, nrw * nrh)) < 0.14:
                ink = np.maximum(ink, cv.dilate(ink, np.ones((2, 2), np.uint8), iterations=1) * 0.65)

        canvas = np.full((64, 64), 255, dtype=np.uint8)
        y0, x0 = (64 - nrh) // 2, (64 - nrw) // 2
        canvas[y0:y0 + nrh, x0:x0 + nrw] = np.clip(255.0 - ink, 0.0, 255.0).astype(np.uint8)
    except Exception as e:
        tqdm.write(f"[{now()}] Błąd resize: {e}. Pomijam ten wycinek.")
        return False

    if curriculum_agent is not None:
        canvas = curriculum_agent.apply(canvas, float(np.max(probs_np)))
        if canvas is None:
            return False

    target_dir = os.path.join(output_root, get_safe_char_name(char_gt), category)
    os.makedirs(target_dir, exist_ok=True)

    with os.scandir(target_dir) as it:
        entries = [e.name for e in it if e.is_file() and e.name.lower().endswith((".png", ".npz"))]

    if not is_pure_mode and sum(f.lower().endswith(".png") for f in entries) >= 300:
        return False

    prefixes = (f.split("_", 1)[0] for f in entries)
    next_idx = max((int(p) for p in prefixes if p.isascii() and p.isdigit()), default=-1) + 1
    base = os.path.join(target_dir, f"{next_idx:04d}_pred_{get_safe_char_name(pred_char)}")
    img_path, npz_path = f"{base}.png", f"{base}.npz"

    if not cv.imwrite(img_path, canvas):
        tqdm.write(f"[{now()}] Błąd zapisu obrazu: {img_path}.")
        return False
    try:
        np.savez(npz_path, context_vec=ctx_np, crnn_probs=probs_np)
    except Exception as e:
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
            except OSError:
                pass
        tqdm.write(f"[{now()}] Błąd zapisu NPZ: {npz_path} ({e}).")
        return False
    return True


if __name__ == "__main__":
    # Gwarancja determinizmu
    seed_everything(3407, deterministic=True)

    writer = SummaryWriter(log_dir=LOG_DIR)

    # Włączenie lepszej obsługi wielu procesów
    try:
        # 'spawn' tworzy nowe procesy od zera, nie kopiując stanu CUDA z procesu głównego
        multiprocessing.set_start_method('spawn', force=True)
        tqdm.write('[INFO] Metoda startu procesów ustawiona na: spawn')
    except RuntimeError:
        pass # Metoda została już ustawiona
    
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    try:
        HAS_MLFLOW = True
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment("CRNN_Word_Recognition")
        mlflow.start_run(run_name="Main_and_Finetune")
    except Exception as e:
        HAS_MLFLOW = False
        tqdm.write(f"Serwer MLflow ({mlflow_uri}) nie odpowiada ({type(e).__name__}: {e}). Logowanie zdalne wyłączone, trening kontynuowany lokalnie.")

    # Czyszczenie pamięci GPU i CPU przed startem
    torch.cuda.empty_cache()
    gc.collect()

    multiprocessing.freeze_support()

    tqdm.write(f"[{now()}] Wykryto środowisko: {'DOCKER' if IS_DOCKER else 'WINDOWS'}")

    # Ustawienie priorytetu procesu na niższy, aby nie blokować innych zadań
    p = psutil.Process(os.getpid())
    try:
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    except (psutil.AccessDenied, psutil.Error):
        pass

    # Inicjalizacja alfabetu i pomocników
    char_list = get_full_htr_char_list()
    encoder = HTREncoder(char_list)
    num_classes = encoder.get_num_classes()
    alphabet_set = set(encoder.char_list)
    polish_words_list = load_sjp_dictionary(SJP_DICTIONARY, alphabet_set, num_desired=30000)

    if polish_words_list:
        tqdm.write(f"[{now()}] Przykładowe słowa w języku polskim: {polish_words_list[:5]}")

    # Inicjalizacja modelu
    model = ResNetCRNN(num_classes).to(DEVICE)

    def ema_avg(avg, model_p, num_avg):
        """ Tworzymy EMA, żeby końcowe wagi nie reagowały nadmiernie na pojedyncze batche.
            Zasada jest taka, że EMA nie liczy gradientów, tylko aktualizuje swoją kopię wag
            po każdym kroku optymalizatora, podążając za modelem z pewnym opóźnieniem. """
        if avg.is_floating_point():
            return avg + 0.001 * (model_p - avg)
        return model_p

    # Tworzymy EMA na device, żeby nie kopiować danych między CPU a GPU
    ema_model = AveragedModel(
        model,
        avg_fn=ema_avg,
        device=DEVICE,
        use_buffers=True,
    )
    scaler = torch.amp.GradScaler('cuda')

    # Zarządzanie historią i checkpointami
    history_path = os.path.join(CHECKPOINT_FOLDER, "training_history.json")
    best_val_loss = float('inf')
    last_total_epoch = 0
    history = {
        'train_loss': [], 'val_loss': [], 'lr_history': [],
        'epoch_labels': [], 'val_focal_loss': []
    }

    # Wczytywanie historii
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r') as f:
                loaded_history = json.load(f)
                if 'step_lrs' in loaded_history: del loaded_history['step_lrs']
                history.update(loaded_history)

            if history.get('train_loss'):
                last_total_epoch = len(history['train_loss'])
                
                dynamic_main_end = 0
                expected_fine_end = 0

                # Sprawdzenie Fazy Fine-tune
                if os.path.exists(FINE_COMPLETE_FILE):
                    best_main_path = os.path.join(CHECKPOINT_FOLDER, "best_cer_model.pth")
                    
                    if os.path.exists(best_main_path):
                        try:
                            tmp_ckpt = torch.load(best_main_path, map_location='cpu', weights_only=False)
                            dynamic_main_end = tmp_ckpt.get('epoch', 0)
                            del tmp_ckpt
                        except Exception:
                            pass
                    
                    expected_fine_end = dynamic_main_end + EPOCHS_FINE_TUNE
                    if last_total_epoch < expected_fine_end:
                        last_total_epoch = expected_fine_end

                # Sprawdzenie Fazy Alignment
                if os.path.exists(ALIGNMENT_COMPLETE_FILE) and expected_fine_end > 0:
                    expected_alignment_end = expected_fine_end + EPOCHS_ALIGN
                    if last_total_epoch < expected_alignment_end:
                        last_total_epoch = expected_alignment_end

            if history.get('val_loss'):
                best_val_loss = min(history['val_loss'])

            tqdm.write(f"[{now()}] Historia wczytana. Startujemy od epoki: {last_total_epoch + 1}")
        except json.JSONDecodeError:
            tqdm.write(f"[{now()}] Plik historii jest uszkodzony (niepoprawny JSON). Start od zera.")
        except PermissionError:
            tqdm.write(f"[{now()}] Brak uprawnień do odczytu pliku {history_path}.")
        except Exception as e:
            tqdm.write(f"[{now()}] Nieoczekiwany błąd historii ({type(e).__name__}): {e}. Start od zera.")
    else:
        tqdm.write(f"[{now()}] Brak historii. Nowy trening.")

    potential_checkpoints = [
        CHECKPOINT_PATH,
        CER_PATH,
        os.path.join(CHECKPOINT_FOLDER, "checkpoint.pth"),
    ]

    # Szukamy dostępnych wag
    found_path = next((p for p in potential_checkpoints if os.path.exists(p)), None)
    if found_path:
        tqdm.write(f"[{now()}] Ładowanie wag z: {os.path.basename(found_path)}")
        loaded_epoch = model.load_weights(found_path, device=DEVICE)

        # Jeśli plik nie miał zapisanego numeru epoki, zostajemy przy tym z historii
        if loaded_epoch > 0:
            last_total_epoch = loaded_epoch

        # Synchronizacja EMA z wczytanymi wagami, żeby uniknąć rozbieżności przy pierwszym kroku optymalizacji
        ema_model.update_parameters(model)
        tqdm.write(f"[{now()}] EMA zsynchronizowane z wczytanymi wagami.")

    # Przygotowanie danych
    if not os.path.exists(DATA_ROOT):
        Preprocessing.preprocess_iam_dataset(RAW_SOURCE_DIR, DATA_ROOT)

    # Val transforms - spójna normalizacja
    val_transform_crnn = alb.Compose([
        alb.Normalize(mean=IAM_MEAN, std=IAM_STD),
        ToTensorV2()
    ])

    # Ładowanie do RAM - zapobiega OOM
    tqdm.write(f"[{now()}] Ładowanie polskiego alfabetu do głównej pamięci RAM.")
    global_char_map = {}
    
    if os.path.exists(OUTPUT_NPZ):
        npz_data = np.load(OUTPUT_NPZ, allow_pickle=True)
        raw_images = npz_data['signs']
        npz_labels = npz_data['labels']
        
        for i, char in enumerate(npz_labels):
            char_key = char.decode('utf-8') if isinstance(char, (bytes, np.bytes_)) else str(char)
            img = raw_images[i].copy() 
            if np.mean(img) > 127:
                img = 255 - img
            if char_key not in global_char_map:
                global_char_map[char_key] = []
            global_char_map[char_key].append(img)
            
        del npz_data, raw_images, npz_labels
        tqdm.write(f"[{now()}] Gotowe. Zbudowano mapę dla {len(global_char_map)} unikalnych znaków PHSF.")
    else:
        tqdm.write(f'Brak pliku PHSF {OUTPUT_NPZ} – pomijam ładowanie glifów PHSF.')

    # Tworzenie zbioru IAM
    train_iam = IAMWordDataset(h5_path=IAM_WORDS_H5_PATH, 
                               transform=get_augmentations("main"),
                               char_list=char_list, 
                               name="IAM_Train",
                               split='train')

    val_iam = IAMWordDataset(h5_path=IAM_WORDS_H5_PATH, 
                             transform=val_transform_crnn,
                             char_list=char_list, 
                             name="IAM_Val",
                             split='val')

    # Unikalne słowa treningowe IAM dla dekodera Beam Search (bez walidacji, żeby nie zawyżać metryk)
    iam_words = list(dict.fromkeys(train_iam.valid_labels))

    # Domyślne puste wartości gwarantują, że dalsze fazy (Fine-tune/Alignment)
    # nie dostaną NameError, jeśli PHSF okaże się niedostępny lub niekompletny
    train_polish_words = []
    val_polish_words = []
    train_polish = []
    val_polish = None

    # Wyznaczamy znaki, które faktycznie posiadają próbki obrazów w PHSF
    available_phsf_chars = {
        c for c, samples in global_char_map.items()
        if samples is not None and len(samples) > 0
    } | {" ", "_"}

    # Filtrujemy słownik przed podziałem 90/10, aby puste lub nieobsługiwane słowa nie zafałszowały proporcji
    valid_polish_words = [
        w for w in polish_words_list
        if isinstance(w, str) and len(w.strip()) > 0 and all(c in available_phsf_chars for c in w)
    ]

    if not global_char_map:
        tqdm.write('Brak glifów PHSF – trenuję wyłącznie na zbiorze IAM!')
        train_dataset = train_iam
        val_dataset = val_iam
    elif not valid_polish_words:
        # Mapa istnieje, ale nie pokrywa żadnego słowa ze słownika
        tqdm.write(
            f'[{now()}] Brak słów z polish_words_list możliwych do wyrenderowania '
            f'przy {len(global_char_map)} glifach PHSF – trenuję wyłącznie na zbiorze IAM!'
        )
        train_dataset = train_iam
        val_dataset = val_iam
    else:
        dropped_words = len(polish_words_list) - len(valid_polish_words)
        if dropped_words > 0:
            tqdm.write(
                f'[{now()}] Odfiltrowano {dropped_words}/{len(polish_words_list)} polskich słów '
                f'z powodu brakujących glifów w PHSF.'
            )

        # Przy >= 2 słowach wymuszamy co najmniej 1 słowo w treningu i 1 w walidacji
        if len(valid_polish_words) >= 2:
            split_idx = min(len(valid_polish_words) - 1, max(1, int(0.9 * len(valid_polish_words))))
            train_polish_words = valid_polish_words[:split_idx]
            val_polish_words = valid_polish_words[split_idx:]
        else:
            # Pojedyncze słowo trafia wyłącznie do treningu, żeby nie dublować go w walidacji
            train_polish_words = valid_polish_words
            val_polish_words = []
            tqdm.write(f'[{now()}] Tylko 1 polskie słowo po filtracji PHSF – dodaję wyłącznie do treningu.')

        train_polish = PolishSyntheticDataset(
            char_map=global_char_map,
            word_list=train_polish_words,
            transform=get_augmentations("main"),
            num_samples=12000,
        )
        train_dataset = ConcatDataset([train_iam, train_polish])

        # Zbiór walidacyjny PHSF tworzymy tylko wtedy, gdy ma przynajmniej jedno słowo
        if val_polish_words:
            val_polish = PolishSyntheticDataset(
                char_map=global_char_map,
                word_list=val_polish_words,
                transform=val_transform_crnn,
                num_samples=None,
                deterministic=True,
            )
            val_dataset = ConcatDataset([val_iam, val_polish])
        else:
            val_dataset = val_iam

    tqdm.write(f'[{now()}] Całkowita liczba próbek: {len(train_dataset) + len(val_dataset)}')
    tqdm.write(f'[{now()}] Próbki treningowe: {len(train_dataset)}, walidacyjne: {len(val_dataset)}')

    # Tworzenie hybrydowego samplera balansującego długość sekwencji i klasy
    sampler, dynamic_weights_map, category_counts = build_length_balanced_sampler(train_dataset)

    tqdm.write(f"[{now()}] Liczebność klas w treningu: {dict(category_counts)}")
    weights_str = ", ".join([f"{k}: {v:.2f}" for k, v in dynamic_weights_map.items()])
    tqdm.write(f"[{now()}] Wagi Balansujące: {weights_str}")

    # Loader używa hybrydowego samplera łączącego polskie znaki już wcześniej
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        num_workers=WORKERS_MAIN,
        collate_fn=collate_fn_dynamic,
        pin_memory=(WORKERS_MAIN > 0),
        prefetch_factor=2 if WORKERS_MAIN > 0 else None,
        persistent_workers=(WORKERS_MAIN > 0),
        worker_init_fn=worker_init_fn
    )

    # Bezpieczny val_loader, bo tamten powodował problemy z wieloma procesami w Dockerze
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn_dynamic,
        pin_memory=False,
        prefetch_factor=None,
        persistent_workers=False,
        worker_init_fn=seed_worker,
        generator=g
    )

    # Main training
    if not os.path.exists(MAIN_PHASE_COMPLETE_FILE):
        tqdm.write(f"[{now()}] Rozpoczynam Fazę Main.")

        decay_params = []
        no_decay_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad: continue
            if 'bias' in name or 'bn' in name or 'norm' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer = optim.NAdam([
            {
                'params': decay_params,
                'weight_decay': 5e-5  # Lekka regularyzacja dla wag głównych
            },
            {
                'params': no_decay_params,
                'weight_decay': 0.0   # Brak regularyzacji dla biasów i BatchNorm
            }
        ], lr=LR_MAIN / DIV_FACTOR)

        # Liczba kroków na epokę liczona przed pętlą z aktualnego train_loader
        steps_per_epoch = math.ceil(int(len(train_loader)) / int(ACCUMULATION_STEPS_MAIN))
        main_scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=LR_MAIN,
            steps_per_epoch=steps_per_epoch,
            epochs=EPOCHS_MAIN, pct_start=PCT_START, div_factor=DIV_FACTOR, final_div_factor=100
        )

        # Odtworzenie stanu optymalizatora, schedulera i scalera z checkpointu przy wznawianiu Main
        start_ep = last_total_epoch if last_total_epoch < EPOCHS_MAIN else 0
        if start_ep > 0:
            restored_states = False
            if os.path.exists(CHECKPOINT_PATH):
                try:
                    resume_ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
                    if isinstance(resume_ckpt, dict) and 'optimizer_state' in resume_ckpt and 'scheduler_state' in resume_ckpt:
                        optimizer.load_state_dict(resume_ckpt['optimizer_state'])
                        main_scheduler.load_state_dict(resume_ckpt['scheduler_state'])
                        if 'scaler_state' in resume_ckpt and scaler is not None:
                            scaler.load_state_dict(resume_ckpt['scaler_state'])
                        restored_states = True
                        tqdm.write(f"[{now()}] Przywrócono stan NAdam, OneCycleLR oraz GradScaler z checkpointu (epoka {start_ep}).")
                    del resume_ckpt
                except Exception as e:
                    tqdm.write(f"[{now()}] Nie udało się przywrócić stanów optymalizatora ({type(e).__name__}: {e}). Używam fallbacku.")

            if not restored_states:
                for _ in range(start_ep * steps_per_epoch):
                    main_scheduler.step()

        # Inicjalizacja paska postępu dla epok
        patience_counter = 0
        main_epoch_bar = epoch_progress_bar(
            range(start_ep, EPOCHS_MAIN),
            total_epochs=EPOCHS_MAIN,
            stage_name="CRNN Main",
            initial=start_ep,
        )
        for epoch in main_epoch_bar:
            main_epoch_bar.set_description_str(f"CRNN Main | Epoka {epoch + 1}/{EPOCHS_MAIN}")
            sampler, dynamic_weights_map, category_counts = build_length_balanced_sampler(
                train_dataset,
                current_epoch=epoch,
                total_epochs=EPOCHS_MAIN,
            )
            weights_str = ", ".join([f"{k}: {v:.2f}" for k, v in dynamic_weights_map.items()])
            tqdm.write(f"[{now()}] Epoka {epoch + 1}/{EPOCHS_MAIN} Main | Wagi Balansujące: {weights_str}")

            train_loader = DataLoader(
                train_dataset,
                batch_size=BATCH_SIZE,
                sampler=sampler,
                shuffle=False,
                num_workers=WORKERS_MAIN,
                collate_fn=collate_fn_dynamic,
                pin_memory=(WORKERS_MAIN > 0),
                prefetch_factor=2 if WORKERS_MAIN > 0 else None,
                persistent_workers=False,
                worker_init_fn=worker_init_fn
            )

            # Trening bez głowicy kontrastowej, na początek model uczy się czytać
            t_loss, e_lrs, e_moms = train_one_epoch(
                model, train_loader, optimizer, scaler, DEVICE, encoder,
                scheduler=main_scheduler, cat_weights=dynamic_weights_map,
                epoch=epoch, use_focal=False,
                use_contrastive=False, writer=writer, acc_steps=ACCUMULATION_STEPS_MAIN,
            )

            # Aktualizacja historii uczenia
            history.setdefault('step_lrs', []).extend(e_lrs)
            history.setdefault('step_moms', []).extend(e_moms)

            # Walidacja
            val_loss = evaluate_loss_only(model, val_loader, DEVICE, encoder)

            # Zapis wyników do historii
            history['train_loss'].append(t_loss)
            history['val_loss'].append(val_loss)
            history['epoch_labels'].append(epoch + 1)

            # Logowanie do TensorBoard
            if writer:
                writer.add_scalar('Loss/Train_Epoch', t_loss, epoch)
                writer.add_scalar('Loss/Validation_Epoch', val_loss, epoch)

            main_epoch_bar.set_postfix(loss=f"{t_loss:.4f}", val=f"{val_loss:.4f}")
            tqdm.write(f"          Loss: {t_loss:.4f} | Val Loss: {val_loss:.4f}")

            last_main_epoch = epoch + 1
            # Tylko jeśli mamy nowy rekord
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                # Tworzymy słownik danych do zapisu
                checkpoint_data = {
                    'model_state': model.state_dict(),
                    'ema_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': main_scheduler.state_dict(),
                    'scaler_state': scaler.state_dict(),
                    'best_loss': val_loss,
                    'epoch': epoch + 1,
                    'history': history
                }

                # Zapisujemy pliki na dysku (w CER_PATH dołączamy epoch, best_loss i ema_state)
                torch.save(checkpoint_data, CHECKPOINT_PATH)
                torch.save({
                    'model_state': checkpoint_data['model_state'],
                    'ema_state': checkpoint_data['ema_state'],
                    'best_loss': checkpoint_data['best_loss'],
                    'epoch': epoch + 1,
                }, CER_PATH)  # Zapasowy model z metadanymi

            else:
                # Jeśli błąd nie spadł, zwiększamy licznik cierpliwości
                patience_counter += 1
                if patience_counter >= PATIENCE_MAIN:
                    tqdm.write(f"Early stopping w epoce {epoch + 1}. Brak poprawy od {patience_counter} epok.")
                    early_stopping_epoch = epoch + 1
                    break

            # Zapis historii do pliku JSON po każdej epoce
            with open(history_path, "w") as f:
                json.dump(history, f, indent=4)

        # Generowanie wykresu po zakonczeniu wszystkich epok w Main
        if 'step_lrs' in history and history['step_lrs']:
            plot_scheduler(history['step_lrs'], history['step_moms'], filename="actual_scheduler_main.png")

            # Zapis do MLFLOW
            if HAS_MLFLOW:
                try:
                    if mlflow.active_run() is not None:
                        mlflow.log_artifact(
                            local_path=os.path.join(VISUAL_DEBUG_DIR, "actual_scheduler_main.png"),
                            artifact_path="schedulers" # Folder wewnątrz dashboardu
                        )
                except (MlflowException, OSError, ValueError, RuntimeError) as e:
                    tqdm.write(f"[{now()}] Błąd zapisu artefaktu MLflow ({type(e).__name__}: {e}). Kontynuuję.")

        """ Zapisywanie checkpointu fallbackowego, jeśli nie istnieje żaden inny, żeby uniknąć sytuacji,
            w której nie mamy żadnych wag po fazie Main. """
        fallback_epoch = locals().get('last_main_epoch', start_ep)
        if not os.path.exists(CHECKPOINT_PATH) and not os.path.exists(CER_PATH):
            fallback_ckpt = {
                'model_state': model.state_dict(),
                'best_loss': best_val_loss,
                'epoch': fallback_epoch,
            }
            torch.save({
                **fallback_ckpt,
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': main_scheduler.state_dict(),
                'scaler_state': scaler.state_dict(),
                'history': history,
            }, CHECKPOINT_PATH)
            torch.save(fallback_ckpt, CER_PATH)
        elif os.path.exists(CHECKPOINT_PATH) and not os.path.exists(CER_PATH):
            shutil.copy2(CHECKPOINT_PATH, CER_PATH)
        elif os.path.exists(CER_PATH) and not os.path.exists(CHECKPOINT_PATH):
            shutil.copy2(CER_PATH, CHECKPOINT_PATH)

        with open(MAIN_PHASE_COMPLETE_FILE, 'w') as f:
            f.write("complete")

        # Czyszczenie
        del train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    # Ścieżka do najlepszego modelu z fazy Main
    best_main_model_path = os.path.join(CHECKPOINT_FOLDER, "best_cer_model.pth")

    if os.path.exists(best_main_model_path):
        try:
            # Ładujemy plik na CPU, żeby uniknąć wycieków pamięci VRAM
            tmp_checkpoint = torch.load(best_main_model_path, map_location='cpu', weights_only=False)

            # Sprawdzamy, czy plik to słownik zawierający klucze
            if isinstance(tmp_checkpoint, dict):
                early_stopping_epoch = tmp_checkpoint.get('epoch', 0)
            else:
                tqdm.write(f'[{now()}] Plik checkpointu zawiera same wagi (brak metadanych). Przyjęto epokę 0.')

            del tmp_checkpoint # Ręczne sprzątanie RAMu

        except FileNotFoundError:
            tqdm.write(f'[{now()}] Nie znaleziono pliku checkpointu. Przyjęto epokę 0.')
        except KeyError:
            tqdm.write(f"[{now()}] Brak klucza 'epoch' w checkpointcie. Przyjęto epokę 0.")
        except Exception as e:
            tqdm.write(f'[{now()}] Nie udało się odczytać epoki z checkpointu ({type(e).__name__}: {e}). Przyjęto 0.')
            

    # Fine tune
    if os.path.exists(MAIN_PHASE_COMPLETE_FILE) and not os.path.exists(FINE_COMPLETE_FILE):
        tqdm.write(f"[{now()}] Rozpoczynam Fazę Fine-tune.")
        
        # Tworzymy zbiory z nowymi, delikatniejszymi augmentacjami dla fine tuning
        fine_transforms = get_augmentations("fine_tune")
        
        train_iam = IAMWordDataset(h5_path=IAM_WORDS_H5_PATH, transform=fine_transforms,
                                   char_list=char_list, name="IAM_Train")

        train_polish = PolishSyntheticDataset(
            char_map=global_char_map,
            word_list=train_polish_words if 'train_polish_words' in locals() else polish_words_list,
            transform=fine_transforms,
            num_samples=12000
        )
        
        # Łączymy zbiory
        fine_tune_dataset = ConcatDataset([train_iam, train_polish])
        
        # Ładujemy najlepsze wagi z fazy main
        best_ckpt_path = CER_PATH if os.path.exists(CER_PATH) else os.path.join(CHECKPOINT_FOLDER, "WordLevelResNetCRNN.pth")
        checkpoint = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)

        # Bezpieczne wczytywanie niezależnie od tego, czy użyto 'model_state' czy 'model_state_dict'
        if isinstance(checkpoint, dict) and ('model_state' in checkpoint or 'model_state_dict' in checkpoint):
            state_key = 'model_state' if 'model_state' in checkpoint else 'model_state_dict'
            model.load_state_dict(checkpoint[state_key])
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        else:
            raise KeyError("Nie znaleziono klucza wag modelu ('model_state' ani 'model_state_dict') w wczytanym pth!")

        # Po wczytaniu wag synchronizujemy EMA, aby uniknąć rozbieżności przy pierwszym kroku optymalizacji
        ema_model = AveragedModel(
            model,
            avg_fn=ema_avg,
            device=torch.device('cpu'),
            use_buffers=True,
        )
        ema_model.update_parameters(model)

        decay_params = []
        no_decay_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            """ Nie stosujemy weight decay dla biasów i BatchNorm, bias to po prostu przesunięcie, a BatchNorm ma już własny mechanizm
                normalizacji wag i statystyk, przez co nakładanie na nie dodatkowej kary L2 (weight decay) prowadzi do
                konfliktu optymalizacyjnego i może destabilizować trening. """
            if "bias" in name or "bn" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        # Ustalanie batch_size, efektywnego wsadu i lr dla fazy Fine tune
        ft_batch_size = int(BATCH_SIZE)
        ft_effective_batch = ft_batch_size * max(1, int(ACCUMULATION_STEPS_FINE))
        ft_lr = 1e-3 * (ft_effective_batch / 32.0)

        """ Zmiana optymalizatora dla fazy Fine tune:
            Zastąpienie adaptacyjnego optymalizatora klasycznym SGD z pędem oraz małym wsadem.
            Uzasadnienie: Klasyczny SGD przy małym batch_size i wygaszanym Learning Rate
            pozwala na stabilne osiadanie w płaskim minimum, które lepiej generalizuje
            na niewidziane pismo ręczne niż ostre minima dużych wsadów.
            Zmniejszono weight_decay do 1e-6, aby zapobiec zapominaniu cech z fazy MAIN. """
        optimizer = optim.SGD([
            {'params': decay_params, 'weight_decay': 1e-6},  # Ochrona przed zerowaniem wag
            {'params': no_decay_params, 'weight_decay': 0.0}
        ], lr=ft_lr, momentum=0.9, nesterov=True)

        # Przeliczenie całkowitej liczby kroków optymalizatora dla fine_scheduler (z uwzględnieniem drop_last)
        est_samples_per_epoch = len(fine_tune_dataset)
        ft_batches_per_epoch = (
            est_samples_per_epoch // ft_batch_size
            if est_samples_per_epoch > ft_batch_size
            else 1
        )
        ft_steps_per_epoch = max(1, math.ceil(ft_batches_per_epoch / ACCUMULATION_STEPS_FINE))
        ft_total_steps = max(1, EPOCHS_FINE_TUNE * ft_steps_per_epoch)

        """ Ostateczne ustawienia harmonogramu OneCycleLR w fazie fine tune, żeby model mógł delikatnie dostroić się
            do trudniejszych przykładów, zachowując stabilność uczenia """
        fine_scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=ft_lr,
            total_steps=ft_total_steps,
            pct_start=0.1,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=100.0,
        )

        # Wczytanie najlepszego rekordu straty walidacyjnej z fazy Main, aby wiedzieć, kiedy poprawa nastąpiła
        raw_loss = checkpoint.get('best_loss') if isinstance(checkpoint, dict) else None
        best_fine_loss = float(raw_loss) if raw_loss is not None else float('inf')
        fine_improved = False

        # Wprowadzamy mechanizm Early Stopping, aby zabezpieczyć model przed przeuczeniem po 3. epoce
        patience = 3
        patience_counter = 0

        use_pin_memory = torch.cuda.is_available()

        # Zabezpieczenie przed brakiem zmiennej early_stopping_epoch przy wznawianiu
        base_epoch = EPOCHS_MAIN
        if 'early_stopping_epoch' in locals():
            base_epoch = early_stopping_epoch
        elif 'checkpoint' in locals() and isinstance(checkpoint, dict) and 'epoch' in checkpoint:
            base_epoch = checkpoint['epoch']

        val_loader = DataLoader(
            val_dataset,
            batch_size=ft_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn_dynamic,
            pin_memory=use_pin_memory,
        )

        tqdm.write(f"[{now()}] Rozpoczynamy Fazę Fine-tune (ft_batch_size={ft_batch_size})")
        model.set_dropout(0.15)

        # Zwalniamy loader z fazy MAIN przed startem fazy Fine-tune
        if 'train_loader' in locals():
            del train_loader
            gc.collect()

        fine_epoch_bar = epoch_progress_bar(
            range(EPOCHS_FINE_TUNE),
            total_epochs=EPOCHS_FINE_TUNE,
            stage_name="CRNN Fine-tune",
            initial=0,
        )
        for epoch in fine_epoch_bar:
            fine_epoch_bar.set_description_str(f"CRNN Fine-tune | Epoka {epoch + 1}/{EPOCHS_FINE_TUNE}")
            current_total_epoch = base_epoch + epoch + 1

            # Zwolnienie poprzedniego train_loader przed utworzeniem nowego samplera
            if 'train_loader' in locals():
                del train_loader
                gc.collect()

            # Aktualizacja samplera i train_loader dla bieżącej epoki Fine-tune
            fine_sampler, dynamic_weights_map, _ = build_length_balanced_sampler(
                fine_tune_dataset,
                current_epoch=epoch,
                total_epochs=EPOCHS_FINE_TUNE,
            )
            sampler_len = len(fine_sampler) if hasattr(fine_sampler, "__len__") else len(fine_tune_dataset)
            train_loader = DataLoader(
                fine_tune_dataset,
                batch_size=ft_batch_size,
                sampler=fine_sampler,
                shuffle=False,
                num_workers=WORKERS_FINE,
                collate_fn=collate_fn_dynamic,
                pin_memory=use_pin_memory,
                persistent_workers=False,
                worker_init_fn=worker_init_fn,
                drop_last=(sampler_len > ft_batch_size),
            )

            # Wykonujemy trening epoki z użyciem kontrastowego CTC/Focal Loss, z dynamicznymi wagami i EMA
            train_loss, e_lrs, e_moms = train_one_epoch(
                model, train_loader, optimizer, scaler, DEVICE, encoder,
                cat_weights=dynamic_weights_map, scheduler=fine_scheduler,
                ema_model=ema_model, epoch=current_total_epoch,
                label_smoothing=0.02,
                use_focal=True,
                acc_steps=ACCUMULATION_STEPS_FINE,
                use_contrastive=True, writer=writer
            )

            # Zapisujemy zebrane dane do historii wykresu
            history.setdefault('step_lrs', []).extend(e_lrs)
            history.setdefault('step_moms', []).extend(e_moms)

            # Logujemy aktualny learning rate i stratę treningową do TensorBoard
            current_lr = optimizer.param_groups[0]['lr']
            if writer:
                writer.add_scalar('LR/Fine_Tune', current_lr, epoch)
                writer.add_scalar('Loss/Fine_Train', train_loss, epoch)

            """ Walidujemy model w trakcie pętli z użyciem czystego CTC/Focal Loss. 
                Wyłączyliśmy ACE, aby wymusić na modelu rygorystyczne wstawianie 
                tokenów BLANK i zachować precyzyjną lokalizację znaków w czasie, 
                co jest kluczowe dla dekodera zachłannego (Greedy) oraz 
                nadchodzącej w architekturze sieci CapsNet. """
            val_loss = evaluate_loss_only(
                model, val_loader, DEVICE, encoder,
                use_focal=False,
            )
            fine_epoch_bar.set_postfix(loss=f"{train_loss:.4f}", val=f"{val_loss:.4f}")
            tqdm.write(f"          Fine Loss: {val_loss:.4f}")

            with open(history_path, "w") as f:
                json.dump(history, f)

            # Zapisujemy model po poprawie, używamy early stopping
            if val_loss < best_fine_loss:
                best_fine_loss = val_loss
                fine_improved = True
                torch.save({
                    'model_state': model.state_dict(),
                    'ema_state': ema_model.module.state_dict() if ema_model is not None else model.state_dict(),
                    'best_loss': best_fine_loss,
                    'epoch': current_total_epoch,
                }, CER_PATH)
                tqdm.write("              └─> Nowy rekord! Zapisano checkpoint modelu i wagi EMA.")
                patience_counter = 0
            else:
                patience_counter += 1
                tqdm.write(f"              └─> Brak poprawy (Cierpliwość: {patience_counter}/{patience})")
                if patience_counter >= patience:
                    tqdm.write("              └─> Early Stopping: Przerywamy fine-tuning, aby uniknąć przeuczenia.")
                    break

        fine_epoch_bar.close()

        # Jawne czyszczenie pamięci po zakończeniu pętli Fine-tune
        for _obj_name in ('train_loader', 'fine_sampler', 'fine_tune_dataset', 'train_iam', 'train_polish', 'fine_scheduler'):
            if _obj_name in globals():
                del globals()[_obj_name]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tqdm.write(f"[{now()}] Przywracanie wag z rekordowej epoki Fine-tune.")
        
        # Odtwarzamy z dysku model, który pobił rekord w pętli
        restore_path = CER_PATH if os.path.exists(CER_PATH) else best_ckpt_path
        checkpoint = torch.load(restore_path, map_location='cpu', weights_only=False)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Nieobsługiwany format checkpointu: {type(checkpoint).__name__}")

        # Sprawdzamy, czy wczytany checkpoint zawiera klucz 'epoch' i czy jest to liczba całkowita
        raw_epoch = checkpoint.get('epoch')
        final_epoch = raw_epoch if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) else int(locals().get('current_total_epoch', base_epoch) or 0)
        raw_state = next((checkpoint[k] for k in ('model_state', 'model_state_dict') if isinstance(checkpoint.get(k), dict) and checkpoint[k]), None)
        if raw_state is None and checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            raw_state = checkpoint
        
        # Jeśli jest EMA, to wczytujemy ją i usuwamy z pamięci, aby nie zajmowała VRAM
        raw_ema = checkpoint.get('ema_state') if locals().get('fine_improved') else None
        ema_state = {k[7:] if k.startswith('module.') else k: v for k, v in raw_ema.items() if k != 'n_averaged'} if isinstance(raw_ema, dict) else None
        del checkpoint, raw_ema

        if not ema_state and raw_state is None:
            raise KeyError("Nie znaleziono klucza wag modelu w wczytanym pth!")

        # Rozpoczynamy ewaluację końcową, aby upewnić się, że zapisany rekord jest faktycznie najlepszy
        model.eval()
        if ema_state:
            model.load_state_dict(ema_state)
            final_fine_loss = evaluate_loss_only(model, val_loader, DEVICE, encoder, use_focal=False)
            if raw_state is not None and not (math.isfinite(final_fine_loss) and final_fine_loss <= best_fine_loss):
                model.load_state_dict(raw_state)
                final_fine_loss = best_fine_loss if math.isfinite(best_fine_loss) else evaluate_loss_only(model, val_loader, DEVICE, encoder, use_focal=False)
                tqdm.write(f"[{now()}] EMA gorsze od model_state — przywrócono surowe wagi ({final_fine_loss:.4f}).")
            else:
                tqdm.write(f"[{now()}] Wybrano wagi EMA rekordu ({final_fine_loss:.4f})." if math.isfinite(final_fine_loss) else f"[{now()}] Ostrzeżenie: niefinity loss EMA ({final_fine_loss:.4f}), brak model_state.")
        else:
            model.load_state_dict(raw_state)
            del raw_state
            raw_state = None
            final_fine_loss = evaluate_loss_only(model, val_loader, DEVICE, encoder, use_focal=False)
            tqdm.write(f"[{now()}] Załadowano surowe wagi model_state ({final_fine_loss:.4f}).")
        del raw_state, ema_state

        tqdm.write(f"[{now()}] Potwierdzony ostateczny loss fazy Fine-tune: {final_fine_loss:.4f}")
        saved_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if 'ema_model' in locals() and ema_model is not None:
            ema_model.module.load_state_dict(saved_state, strict=True)
        torch.save({
            'model_state': saved_state,
            'ema_state': saved_state,
            'best_loss': final_fine_loss if math.isfinite(final_fine_loss) else best_fine_loss,
            'epoch': final_epoch,
        }, CER_PATH)
        del saved_state

        with open(FINE_COMPLETE_FILE, 'w') as f:
            f.write(f"Zakończono: {time.ctime()}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Klastrowanie Cech
    if os.path.exists(FINE_COMPLETE_FILE) and not os.path.exists(ALIGNMENT_COMPLETE_FILE):
        tqdm.write(f"[{now()}] Dostosowywanie mapy cech w sposób przydatny dla CapsNet przy użyciu Center i Separation Loss.")
        
        # Wczytanie najlepszego modelu SWA z poprzedniej fazy
        tqdm.write(f"[{now()}] Wczytywanie wygładzonych wag SWA do klastrowania.")
        checkpoint = torch.load(CER_PATH, map_location=DEVICE, weights_only=False)

        # Bezpieczne wczytywanie niezależnie od tego, czy użyto 'model_state' czy 'model_state_dict'
        state_key = 'model_state' if 'model_state' in checkpoint else ('model_state_dict' if 'model_state_dict' in checkpoint else None)
        if state_key is None:
            raise KeyError("Nie znaleziono klucza wag modelu ('model_state' ani 'model_state_dict') w wczytanym pth!")
        model.load_state_dict(checkpoint[state_key])

        model.to(DEVICE)

        # Zapis bazowej kopii wag sprzed Alignment (do walidacji CER/WER i ewentualnego rollbacku po pętli)
        baseline_ckpt_path = os.path.join(CHECKPOINT_FOLDER, "pre_alignment_best.pth")
        torch.save({
            'epoch': checkpoint.get('epoch', 0) if isinstance(checkpoint, dict) else 0,
            'model_state': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            'best_loss': checkpoint.get('best_loss', float('inf')) if isinstance(checkpoint, dict) else float('inf'),
        }, baseline_ckpt_path)
        tqdm.write(f"[{now()}] Zapisano bazowy checkpoint sprzed Alignment: {baseline_ckpt_path}")

        # Zamrożenie wizualnego ekstraktora
        for param in model.cnn.parameters():
            param.requires_grad = False
            
        tqdm.write(f"[{now()}] Zamrożono kręgosłup ResNet. Trenowanie wyłącznie BiLSTM i Głowic Projekcyjnych.")

        if 'fine_tune_dataset' not in locals():
            tqdm.write(f'[{now()}] Odtwarzanie zbioru danych dla fazy Alignment z augmentacjami fine_tune.')
            fine_transforms = get_augmentations("fine_tune")

            # IAM, dla przyzwyczajenia modelu do naturalnego pisma
            train_iam = IAMWordDataset(
                h5_path=IAM_WORDS_H5_PATH,
                transform=fine_transforms,
                char_list=char_list,
                name="IAM_Train",
                split='train',
            )

            # PHSF, żeby nie zapominał polskich znaków (z tą samą ochroną przed pustą mapą lub listą słów)
            phsf_train_words = train_polish_words if 'train_polish_words' in locals() else polish_words_list
            if len(global_char_map) > 0 and phsf_train_words:
                train_polish = PolishSyntheticDataset(
                    char_map=global_char_map,
                    word_list=phsf_train_words,
                    transform=fine_transforms,
                    num_samples=12000,
                )
                fine_tune_dataset = ConcatDataset([train_iam, train_polish])
            else:
                tqdm.write(f"[{now()}] Brak glifów lub słów PHSF – faza Alignment wyłącznie na zbiorze IAM.")
                train_polish = []
                fine_tune_dataset = train_iam

        # Zbieranie aktywnych parametrów
        decay_params = []
        no_decay_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad: continue
            if "bias" in name or "bn" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        # Inicjalizacja Center Loss
        center_criterion = CenterLoss(num_classes=num_classes, feat_dim=1024, device=DEVICE)
        
        # Optymalizator dla samych centroidów (wymaga wyższego LR)
        optimizer_center = optim.SGD(center_criterion.parameters(), lr=0.5)

        # Optymalizator dla sieci (bardzo powolne, bezpieczne modyfikacje wag)
        optimizer_align = optim.SGD([
            {'params': decay_params, 'weight_decay': 1e-5},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ], lr=1e-5, momentum=0.9)

        # Używamy loadera z fazy fine_tune (bez agresywnych zniekształceń geometrycznych)
        train_loader_align = DataLoader(
            fine_tune_dataset, batch_size=BATCH_SIZE, num_workers=WORKERS_FINE,
            collate_fn=collate_fn_dynamic, pin_memory=False, worker_init_fn=worker_init_fn, shuffle=True
        )

        # Dodajemy zmienną do śledzenia rekordu przed rozpoczęciem pętli
        best_align_loss = float('inf')

        # Bezpieczne pobranie bazowej epoki przed startem klastrowania
        safe_base = early_stopping_epoch if 'early_stopping_epoch' in locals() else last_total_epoch

        # Początkowe wartości, w fazie Aligment zaczynamy od nieskończoności, żeby każdy pierwszy wynik był lepszy i zapisywał się jako rekord
        best_align_loss = float('inf')
        best_align_saved = False

        align_epoch_bar = epoch_progress_bar(
            range(EPOCHS_ALIGN),
            total_epochs=EPOCHS_ALIGN,
            stage_name="CRNN Alignment",
            initial=0,
        )
        for epoch in align_epoch_bar:
            align_epoch_bar.set_description_str(f"CRNN Alignment | Epoka {epoch + 1}/{EPOCHS_ALIGN}")
            current_align_epoch = epoch + 1
            current_total_epoch = safe_base + current_align_epoch
            
            # Włączamy tryb train, ale wymuszamy Dropout na poziomie 0.1, żeby utrzymać stabilność
            model.set_dropout(0.1)

            # Wywołanie ze stratami pomocniczymi do przemodelowania dla CapsNet
            train_loss, _, _ = train_one_epoch(
                model, train_loader_align, optimizer_align, scaler, DEVICE, encoder, 
                cat_weights=dynamic_weights_map, scheduler=None, # Brak schedulera - stały, niski LR
                epoch=current_total_epoch, label_smoothing=0.01,
                use_focal=True,
                acc_steps=ACCUMULATION_STEPS_FINE,
                use_contrastive=True,
                center_criterion=center_criterion,
                optimizer_center=optimizer_center,
                lambda_center=0.0001, # Siła przyciągania klas
                lambda_separation=0.0005, # Siła odpychania klas
                writer=writer
            )

            # Szybka walidacja, by upewnić się, że CTC Loss nie rośnie
            align_val_loss = evaluate_loss_only(
                model, val_loader, DEVICE, encoder, 
                use_focal=True
            )
            align_epoch_bar.set_postfix(loss=f"{train_loss:.4f}", val=f"{align_val_loss:.4f}")
            tqdm.write(f"          Align Loss: {align_val_loss:.4f} | Aux (Center/Sep) Aktywne")

            # Gwarancja zapisu najlepszego wyniku
            if align_val_loss < best_align_loss:
                best_align_loss = align_val_loss
                best_align_saved = True
                
                final_aligned_path = os.path.join(CHECKPOINT_FOLDER, "CRNN_Aligned_for_CapsNet.pth")
                
                """ Tutaj też ACE loss jest lepszym wyborem, ponieważ nie zmusza sieci do wstawiania sztucznych 
                    tokenów [blank] między literami. Agreguje on prawdopodobieństwa znaków na całym wycinku, co pozwala na 
                    naturalne modelowanie połączonego pisma odręcznego. Zapobiega to wymuszaniu pustych odstępów i
                    ułatwia późniejszą weryfikację rzeczywistych kształtów znaków przez moduł CapsNet. """
                checkpoint_data = {
                    'epoch': current_total_epoch,
                    'model_state': model.state_dict(),
                    'best_loss': best_align_loss
                }
                
                # Zapis finalnego, przygotowanego pod CapsNet modelu
                torch.save(checkpoint_data, final_aligned_path)
                
                # Nadpisujemy także CER_PATH, żeby proces eksportu na pewno używał tej wersji
                torch.save(checkpoint_data, CER_PATH)
                
                tqdm.write(f"              └─> Nowy rekord Alignment! Zapisano checkpoint pod CapsNet.")

        # Po zakończeniu pętli Alignment, sprawdzamy walidację CER/WER i ewentualnie przywracamy wagi sprzed Alignment
        final_aligned_path = os.path.join(CHECKPOINT_FOLDER, "CRNN_Aligned_for_CapsNet.pth")
        if locals().get("best_align_saved", False) and os.path.exists(final_aligned_path):
            best_align_ckpt = torch.load(final_aligned_path, map_location=DEVICE, weights_only=False)
            if isinstance(best_align_ckpt, dict) and 'model_state' in best_align_ckpt:
                model.load_state_dict(best_align_ckpt['model_state'])
                model.to(DEVICE)
            del best_align_ckpt

        # Tworzymy loader walidacyjny dla Alignment, żeby ocenić CER/WER
        align_val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_fn_dynamic,
            num_workers=0,
        )
        post_align_metrics = evaluate_full_metrics(model, align_val_loader, DEVICE, encoder, decoder=None)
        post_align_cer = float(post_align_metrics.get("overall", {}).get("cer", float("inf")))
        post_align_wer = float(post_align_metrics.get("overall", {}).get("wer", float("inf")))

        final_aligned_path = os.path.join(CHECKPOINT_FOLDER, "CRNN_Aligned_for_CapsNet.pth")
        baseline_ckpt_path = os.path.join(CHECKPOINT_FOLDER, "pre_alignment_best.pth")
        if os.path.exists(baseline_ckpt_path):
            try:
                pre_ckpt = torch.load(baseline_ckpt_path, map_location="cpu", weights_only=False)
                pre_state = (
                    pre_ckpt.get("ema_state")
                    or pre_ckpt.get("model_state")
                    or pre_ckpt.get("model_state_dict")
                )
                if isinstance(pre_state, dict):
                    backup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(pre_state, strict=False)
                    model.to(DEVICE)
                    pre_align_metrics = evaluate_full_metrics(model, align_val_loader, DEVICE, encoder, decoder=None)
                    pre_align_cer = float(pre_align_metrics.get("overall", {}).get("cer", float("inf")))
                    if post_align_cer > pre_align_cer + 1.0:
                        tqdm.write(
                            f"[{now()}] Rollback Alignment: CER wzrosło z {pre_align_cer:.2f}% na {post_align_cer:.2f}%. Przywracam wagi sprzed Alignment."
                        )
                        model.load_state_dict(pre_state, strict=False)
                        model.to(DEVICE)
                        restored_ckpt = {
                            "epoch": safe_base + EPOCHS_ALIGN,
                            "model_state": model.state_dict(),
                            "best_loss": pre_ckpt.get("best_loss", best_align_loss),
                        }
                        torch.save(restored_ckpt, final_aligned_path)
                        torch.save(restored_ckpt, CER_PATH)
                    else:
                        model.load_state_dict({k: v.to(DEVICE) for k, v in backup_state.items()}, strict=False)
                        tqdm.write(
                            f"[{now()}] Walidacja po Alignment: CER {post_align_cer:.2f}% (przed: {pre_align_cer:.2f}%), WER {post_align_wer:.2f}%."
                        )
                    del backup_state
                del pre_ckpt
            except Exception as e:
                tqdm.write(f"[{now()}] Ostrzeżenie podczas walidacji po Alignment ({type(e).__name__}: {e}).")

        del align_val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with open(ALIGNMENT_COMPLETE_FILE, 'w') as f:
            f.write(f"Zakończono: {time.ctime()}")

        tqdm.write(f"[{now()}] Faza Pre-CapsNet Alignment zakończona sukcesem. Przestrzeń cech została rozseparowana.")
        
        # Czyszczenie pamięci
        del train_loader_align, optimizer_align, optimizer_center, center_criterion
        gc.collect()
        torch.cuda.empty_cache()

    # Eksport dla CapsNet i raport
    if os.path.exists(ALIGNMENT_COMPLETE_FILE):
        # Fallback do najlepszego modelu
        final_model_path = CER_PATH
        tqdm.write(f"[{now()}] Rozpoczynam eksport na podstawie modelu: {os.path.basename(final_model_path)}")

        # Ładowanie wag do modelu
        model.load_weights(final_model_path)
        model.eval()

        # Używamy zbioru słów
        export_loader = DataLoader(
            val_dataset, 
            batch_size=1, # Tylko 1, żeby ograniczyć problemy z łączeniem sekwencji o różnych długościach
            shuffle=False,
            collate_fn=collate_fn_dynamic, # Używamy funkcji collate dla słów
            num_workers=0 # Nie używamy wielu wątków, żeby uniknąć problemów z HDF5 i zakleszczeniem
        )

        tqdm.write(f"[{now()}] Skanowanie walidacji do kalibracji progów niepewności.")
        
        # Beam search, żeby poradzić sobie z kompletnym nonsensem
        try:
            # Dopiero w try, bo nie jest to wymagane do samego treningu, żeby nie przerywać procesu, jeśli ktoś nie ma pyctcdecode
            from pyctcdecode import build_ctcdecoder
            ctc_vocab = ["" if c == "[blank]" else c for c in encoder.char_list]

            # Polski + Angielski
            combined_unigrams = list(dict.fromkeys(polish_words_list + iam_words))

            beam_decoder = build_ctcdecoder(ctc_vocab, unigrams=combined_unigrams)
            tqdm.write(f"[{now()}] Zainicjalizowano pyctcdecode do korekty wizji (Słownik: {len(combined_unigrams)} słów).")
        except ImportError:
            beam_decoder = None
            tqdm.write(f"[{now()}] Brak pyctcdecode (pip install pyctcdecode). Używam dekodowania zachłannego.")

        # Wyliczenie idealnego progu odcinającego bełkot z pustego tła
        best_blank_thresh = calibrate_blank_threshold(model, export_loader, DEVICE, encoder, num_batches=20)
        
        # Wstrzyknięcie znalezionego progu do encodera na stałe
        encoder.blank_threshold = best_blank_thresh

        val_calibration_data = []
        eval_records = []
        with torch.no_grad():
            for batch in tqdm(export_loader, desc="Zbieranie logitów"):
                if batch is None:
                    continue
                imgs, lbls = batch[0].to(DEVICE), batch[1]

                output = model(imgs)
                lp = output[0] if isinstance(output, (tuple, list)) else output
                if lp.dim() == 3 and lp.shape[0] == imgs.size(0) and lp.shape[1] != imgs.size(0):
                    lp = lp.permute(1, 0, 2)

                # Beam Search + Visual Veto lub Greedy, żeby porównać wyniki obu metod, prostej i złożonej
                if beam_decoder:
                    preds_strings = encoder.decode_beam_search(lp, beam_decoder)
                else:
                    preds_strings, _ = encoder.decode_greedy(lp)

                lp_b_cpu = lp.detach().permute(1, 0, 2).cpu().float()
                del imgs, output, lp

                for gt, pred, logit in zip(lbls, preds_strings, lp_b_cpu):
                    gt_s, pred_s = str(gt), str(pred)
                    logit_cpu = logit.unsqueeze(1).clone(memory_format=torch.contiguous_format)
                    eval_records.append((gt_s, pred_s, logit_cpu))
                    val_calibration_data.append({
                        'log_probs': logit_cpu,
                        'is_error': gt_s != pred_s
                    })
                del lp_b_cpu

        # Uruchomienie Grid Search i wyciągnięcie najlepszych parametrów, dążymy do wyłapania 2/3 błędów
        best_params = optimize_uncertainty_thresholds(val_calibration_data, min_recall=0.66, min_precision=0.50)
        del val_calibration_data

        OPT_T = best_params.get('T', 1.5)
        OPT_CONF = best_params.get('conf', 0.75)
        OPT_MARGIN = best_params.get('margin', 0.15)

        # Budowa raportu z już zebranych logitów CPU (bez drugiego przejścia modelu po val_dataset)
        results_for_report = [
            {
                'gt': gt_s,
                'pred': pred_s,
                'dist': edit_distance(gt_s, pred_s),
                'uncertain': len(model.get_uncertainty_zones(
                    logit_cpu,
                    margin_threshold=OPT_MARGIN,
                    conf_threshold=OPT_CONF,
                    temperature=OPT_T,
                )) > 0,
            }
            for gt_s, pred_s, logit_cpu in eval_records
        ]
        del eval_records
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tqdm.write(f"[{now()}] Analiza pomyłek i eksport wycinków dla CapsNet.")
        
        # W samym eksporcie opieramy się tylko na faktycznym kształcie pikseli dla CapsNeta
        from Data.CapsNetCropsExport import export_error_crops_for_capsnet

        """ Przekazujemy wycinki, które model uznał za niepewne, wraz z ich etykietami i pewnościami. CapsNet będzie trenowany na tych
            wycinkach, aby nauczyć się rozpoznawać trudne przypadki i poprawiać ogólną dokładność modelu. """
        seg_agent = CognitiveSegmentationAgent()
        export_error_crops_for_capsnet(
            model,
            export_loader,
            DEVICE,
            encoder,
            CAPSNET_DATA_DIR,
            opt_margin=OPT_MARGIN,
            opt_conf=OPT_CONF,
            opt_t=OPT_T,
            iam_mean=IAM_MEAN,
            iam_std=IAM_STD,
            get_preds=get_preds,
            edit_distance=edit_distance,
            save_ctc_slice=_save_ctc_slice,
            seg_agent=seg_agent,
            target_pure_total=10**9,
        )

        # Zwalnianie starego loadera i czyszczenie pamięci
        gc.collect()
        
        # Bezpieczna reinicjalizacja w głównym wątku, aby uniknąć zakleszczenia HDF5
        export_loader = DataLoader(
            val_dataset, 
            batch_size=1, 
            shuffle=False,
            collate_fn=collate_fn_dynamic, 
            num_workers=0
        )

        # Zbieranie danych do raportu CER/WER i niepewności
        results_for_report = []
        with torch.no_grad():
            for batch in tqdm(export_loader, desc="Generowanie raportu"):
                if batch is None: continue
                # Dekompozycja batcha ze standardowego collate_fn_dynamic
                imgs = batch[0].to(DEVICE)
                lbls = batch[1]
                
                output = model(imgs)
                lp = output[0] if isinstance(output, (tuple, list)) else output
                
                # Zapewnienie stałego wymiaru czasu dla dekodera
                if float(lp.shape[0]) == float(imgs.size(0)):
                    lp = lp.permute(1, 0, 2)
                    
                # Używamy dekodera z Visual Veto, zapobiegającego nadmiernej gadatliwości modelu
                if beam_decoder:
                    preds_strings = encoder.decode_beam_search(lp, beam_decoder)
                else:
                    preds_strings, _ = encoder.decode_greedy(lp)

                # Dla wygody analizy niepewności, permutujemy z powrotem na [Batch, Time, Class]
                lp_b = lp.permute(1, 0, 2)
                for gt, pred, logit in zip(lbls, preds_strings, lp_b):
                    results_for_report.append({
                        'gt': str(gt), 'pred': str(pred),
                        'dist': edit_distance(str(gt), str(pred)),
                        'uncertain': len(model.get_uncertainty_zones(logit.unsqueeze(1), margin_threshold=OPT_MARGIN, conf_threshold=OPT_CONF, temperature=OPT_T)) > 0
                    })

        # Wykresy (Mapy uwagi)
        try:
            sample_batch = next(iter(export_loader))
            if sample_batch is not None and len(sample_batch) > 0:
                images = sample_batch[0]
                sample_img = images[0].unsqueeze(0).to(DEVICE)
                attn_save_path = os.path.join(VISUAL_DEBUG_DIR, "sample_attention_map.png")
                visualize_attention_map(model, sample_img, attn_save_path)
                tqdm.write(f"[{now()}] Wygenerowano przykładową mapę uwagi w: {attn_save_path}")
            else:
                tqdm.write(f"[{now()}] Warning: export_loader zwrócił pusty batch.")
        except StopIteration:
            tqdm.write(f"[{now()}] export_loader jest pusty (brak danych do wizualizacji).")
        except RuntimeError as re:
            if "out of memory" in str(re).lower():
                tqdm.write(f"[{now()}] Brak pamięci VRAM na mapę uwagi. Pomijam.")
            else:
                tqdm.write(f"[{now()}] Błąd PyTorch podczas wizualizacji: {re}")
        except OSError as oe:
            tqdm.write(f"[{now()}] Nie można zapisać mapy uwagi (uprawnienia/ścieżka): {oe}")
        except Exception as e:
            tqdm.write(f"[{now()}] Nieoczekiwany błąd wizualizacji ({type(e).__name__}): {e}")

        del export_loader
        gc.collect()
        time.sleep(1) # Dajemy systemowi sekundę na zamknięcie wątków

        # Generacja raportu końcowego
        generate_final_report(results=results_for_report,
                              output_path=os.path.join(CHECKPOINT_FOLDER, "final_thesis_report_words.txt"),
                              plot_path=os.path.join(VISUAL_DEBUG_DIR, "uncertainty_coverage_chart_words.png"))

        tqdm.write(f"[{now()}] Liczenie szczegółowych metryk z Beam Search.")

        # Możemy użyć tego samego loadera, ładując go element po elemencie do dokładnych statystyk
        detailed_loader = DataLoader(val_dataset, batch_size=1, collate_fn=collate_fn_dynamic)
        
        # Beam decoder do ostatecznej oceny
        detailed_results = evaluate_full_metrics(model, detailed_loader, DEVICE, encoder, decoder=beam_decoder)
        
        # Na koniec zapisujemy szczegółowe metryki do pliku JSON, aby można było je później analizować
        with open(os.path.join(CHECKPOINT_FOLDER, "final_metrics_report_words.json"), "w") as f:
            json.dump(detailed_results, f, ensure_ascii=False, indent=4)

        # I zamykamy TensorBoard i MLFLOW, jeśli były używane
        writer.close()
        if HAS_MLFLOW:
            try:
                if mlflow.active_run() is not None:
                    mlflow.end_run()
            except (MlflowException, OSError, ValueError, RuntimeError) as e:
                tqdm.write(f"[{now()}] Nie udało się zamknąć runu MLflow ({type(e).__name__}: {e}).")
        tqdm.write(f"[{now()}] Wszystkie raporty, zbiory danych i checkpointy CRNN zostały pomyślnie wygenerowane.")
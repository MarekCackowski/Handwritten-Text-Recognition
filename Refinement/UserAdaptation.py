import os
import json
from pathlib import Path
import torch
import gc
import cv2 as cv
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime
from Models.ResNetCRNNWordRecognition import (
    ResNetCRNN, collate_fn_dynamic, get_augmentations
)
from Models import DeepCapsNetCharRecognition
from App.CRNNCNTRHCR import CRNNInferencePipeline
from Preprocessing.OpticalLayoutRecognition import LineToWordSegmentor
from Preprocessing.Preprocessing import Preprocessing
from Refinement.HybridBayesianActiveLearning import (
    ActiveLearningManager,
    JointFeedbackFineTuner,
    FeedbackAugmentor,
    UserCorrectionDataset
)
from Models.TransformerDictionaryRefinement import (
    CascadeRefinementNetwork,
    run_transformer_adaptation
)

def now():
    """ Obecna godzina w formacie HH:MM:SS. """
    return datetime.now().strftime("%H:%M:%S")


class CTCLabelEncoder:
    """ Encoder znaków. Zarządza mapowaniem znaków i dekodowaniem sekwencji CTC. """
    def __init__(self, chars):
        self.chars = chars
        self.char_to_idx = {char: i + 1 for i, char in enumerate(chars)}
        self.idx_to_char = {i + 1: char for i, char in enumerate(chars)}
        self.idx_to_char[0] = ""  # CTC Blank
        self.vocab_size = len(chars) + 1

    def encode(self, text):
        return torch.LongTensor([self.char_to_idx[c] for c in text if c in self.char_to_idx])


def run_integrated_pipeline() -> None:
    """ Główna funkcja uruchamiająca zintegrowany proces adaptacji użytkownika i kwantyzacji INT8. """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    user_data_root = Path(os.getenv("USER_DATA_ROOT", "/app/user_data"))
    user_id = os.getenv("HTR_USER_ID", "default_user")
    language = os.getenv("HTR_LANGUAGE", "pl")
    fine_complete_file = user_data_root / "fine_tuning_complete.flag"
    checkpoint_dir = Path(os.getenv("CHECKPOINT_BASE", "/app/output_data/checkpoints"))
    matrix_path = checkpoint_dir / "refiner_cache" / "confusion_matrix.npy"
    json_transformer_path = user_data_root / f"{user_id}_hard_cases.json"

    if not (user_data_root.exists() and fine_complete_file.exists()):
        return

    tqdm.write(f"[{now()}] ROZPOCZYNAM ZINTEGROWANĄ ADAPTACJĘ BAYESOWSKĄ")

    with ActiveLearningManager(user_id=user_id, storage_base=user_data_root, language=language) as al_manager:
        current_paths = al_manager.get_model_paths(use_onnx=False)

        # 1. Przygotowanie CRNN
        ckpt = torch.load(current_paths["crnn"], map_location=device)
        sd_crnn = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        char_list = ckpt.get("char_list", []) if isinstance(ckpt, dict) else []
        encoder = CTCLabelEncoder(char_list)

        model = ResNetCRNN(encoder.vocab_size).to(device)
        model.load_state_dict(sd_crnn)

        # 2. Selekcja najtrudniejszych próbek (MC Dropout)
        bayes_samples = al_manager.get_training_data(
            model=model,
            transform=get_augmentations("val"),
            top_k=200,
            num_passes=10,
        )

        if not bayes_samples:
            tqdm.write(f"[{now()}] Brak nowych danych do adaptacji (Top-K nie znalazło wystarczająco dużo błędów).")
            return

        u_train_ds = UserCorrectionDataset(bayes_samples, get_augmentations("fine_tune"))
        u_train_loader = DataLoader(u_train_ds, batch_size=4, shuffle=True, collate_fn=collate_fn_dynamic)

        # 3. Przygotowanie CapsNet
        ckpt_caps = torch.load(current_paths["caps"], map_location=device)
        sd_caps = ckpt_caps["model_state"] if isinstance(ckpt_caps, dict) and "model_state" in ckpt_caps else ckpt_caps
        caps_chars = (
            list(ckpt_caps["char_list"])
            if isinstance(ckpt_caps, dict) and ckpt_caps.get("char_list")
            else list(char_list) + ["~", " "]
        )
        n_classes_caps = (
            int(ckpt_caps["num_classes"])
            if isinstance(ckpt_caps, dict) and "num_classes" in ckpt_caps
            else (
                int(sd_caps["digit_caps.weights"].shape[1])
                if isinstance(sd_caps, dict) and "digit_caps.weights" in sd_caps
                else len(caps_chars)
            )
        )

        model_caps = DeepCapsNetCharRecognition.CapsNet(num_classes=n_classes_caps, context_dim=1024).to(device)
        model_caps.load_state_dict(sd_caps, strict=False)
        model_caps.idx_to_char = {i: c for i, c in enumerate(caps_chars)}

        # 4. Joint Fine-Tuning (CRNN + CapsNet)
        joint_tuner = JointFeedbackFineTuner(model, model_caps, None, encoder, device, language=language)
        augmentor = FeedbackAugmentor()
        segmentor = LineToWordSegmentor()

        tqdm.write(f"[{now()}] Rozpoczynam wspólne dostrajanie CRNN + CapsNet na podstawie danych użytkownika.")
        for batch in tqdm(u_train_loader, desc="Joint Fine-Tuning"):
            if batch is None:
                continue
            images, labels = batch[0], batch[1]
            if images.dim() == 4:
                for img, lbl in zip(images, labels):
                    aug_imgs = augmentor.generate_variations(img.unsqueeze(0), 3)
                    joint_tuner.fine_tune_on_feedback(
                        images_batch=aug_imgs,
                        original_pred_text=lbl,
                        corrected_text=lbl,
                        segmentor=segmentor,
                        prev_context="",
                    )

        joint_tuner.finalize_session_learning()

        # Generowanie par i adaptacja Transformera
        tqdm.write(f"[{now()}] Generowanie logów dla Transformera i UI.")
        transformer_data = []
        inference_pipe = CRNNInferencePipeline(model, char_list, device)
        inference_pipe.refiner = CascadeRefinementNetwork(model_caps, char_list, encoder, matrix_path=str(matrix_path))

        # Przechodzimy w tryb ewaluacji, aby uniknąć aktualizacji wag podczas generowania logów
        model.eval()
        model_caps.eval()
        with torch.no_grad():
            for img_path, label in bayes_samples:
                # Najpierw wczytujemy obraz w skali szarości i skalujemy go do wysokości 64 pikseli, zachowując proporcje szerokości
                raw_img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
                if raw_img is None:
                    continue
                if np.mean(raw_img) < 127:
                    raw_img = cv.bitwise_not(raw_img)
                h, w = raw_img.shape
                if h == 0 or w == 0:
                    continue
                new_w = max(16, int(w * (64.0 / h)))
                crop_res = cv.resize(raw_img, (new_w, 64), interpolation=cv.INTER_CUBIC)
                _, crop_bin = cv.threshold(crop_res, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

                # Przygotowanie tensorów wejściowych dla CRNN i CapsNet
                t_c = (torch.from_numpy(crop_bin).float().unsqueeze(0) / 255.0 - 0.8491) / 0.2259
                caps_ready = Preprocessing.standardize_ink_thickness(cv.bitwise_not(crop_bin), target_thickness=3)
                t_k = (torch.from_numpy(caps_ready).float().unsqueeze(0) / 255.0 - 0.1307) / 0.3081

                # Dokonujemy predykcji przy użyciu CRNN i CapsNet, a następnie zapisujemy wyniki do listy transformer_data
                if res := inference_pipe.predict_batch([t_c], [t_k]):
                    r = res[0]
                    vision_out = str(r.get("caps_result") or r.get("final_result") or "").strip()
                    transformer_data.append({
                        "vision_output": vision_out,
                        "ground_truth": label,
                        "context": "",
                        "confidence": float(r.get("caps_confidence", r.get("confidence", 0.0))),
                        "needs_fix": vision_out != label,
                        "crnn_result": r.get("crnn_result", ""),
                        "final_result": r.get("final_result", ""),
                        "uncertain_zones": r.get("uncertain_zones", []),
                    })

    
        json_transformer_path.parent.mkdir(parents=True, exist_ok=True)
        json_transformer_path.write_text(json.dumps(transformer_data, ensure_ascii=False, indent=4), encoding="utf-8")

        lora_tmp_dir: Path | None = None
        if len(transformer_data) >= 50:
            lora_tmp_dir = user_data_root / user_id / "lora_weights_staging"
            run_transformer_adaptation(
                json_data_path=str(json_transformer_path),
                model_path=current_paths["trans"],
                output_path=str(lora_tmp_dir),
                matrix_path=str(matrix_path),
                encoder=encoder,
                language=language,
            )

        # Atomowy zapis wersji (.pth + Transformer) + kwantyzacja INT8 + aktualizacja latest/
        al_manager.save_optimized_cascade(
            model,
            caps=model_caps,
            encoder=encoder,
            transformer_dir=lora_tmp_dir,
        )
        al_manager.mark_samples_as_trained()

        del model, model_caps, joint_tuner, inference_pipe
        torch.cuda.empty_cache()
        gc.collect()

        tqdm.write(f"[{now()}] KOMPLETNA ADAPTACJA I KWANTYZACJA INT8 ZAKOŃCZONA.")
        

if __name__ == "__main__":
    run_integrated_pipeline()
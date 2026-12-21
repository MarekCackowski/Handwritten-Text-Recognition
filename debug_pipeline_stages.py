from tqdm import tqdm
import os
from pathlib import Path
import cv2 as cv
import numpy as np
import torch

from CRNNCNTRHCR import (
    CRNNInferencePipeline,
    ImagePreprocessor,
    WordLevelResNetCRNN,
    load_char_list,
    TRANSFORMER_DIR,
)


def inspect_pipeline_stages(
    image_path: str = "data/PHSF/inwokacja/png/inwokacja_0_98_M_2H.png",
    language: str = "pl",
    save_crops_dir: str = "debug_crops",
    max_words_to_print: int = 15,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tqdm.write(f"=== DIAGNOSTYKA POTOKU HCR (urządzenie: {device}, język: {language.upper()}) ===")
    char_list = load_char_list()
    tqdm.write(f"[ETAP 0] Liczba klas w char_list: {len(char_list)} | Pierwsze 10: {char_list[:10]}")
    crnn_model = WordLevelResNetCRNN(num_classes=len(char_list)).to(device)
    transformer_path = str(TRANSFORMER_DIR) if Path(TRANSFORMER_DIR).exists() else None

    pipeline = CRNNInferencePipeline(
        crnn_model=crnn_model,
        char_list=char_list,
        device=device,
        transformer_path=transformer_path,
        verbose=True,
        language=language,
    )

    crnn_param_sum = sum(p.abs().sum().item() for p in pipeline.model.parameters())
    caps_param_sum = sum(p.abs().sum().item() for p in pipeline.capsnet.parameters())
    tqdm.write(f"[ETAP 0] Suma |wag| CRNN: {crnn_param_sum:.2f} | Suma |wag| CapsNet: {caps_param_sum:.2f}")
    tqdm.write(f"[ETAP 0] Aktywna sesja ONNX: {pipeline.ort_session is not None} ({getattr(pipeline, 'onnx_path', 'brak')})")
    img = cv.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Nie znaleziono pliku obrazu: {image_path}")

    os.makedirs(save_crops_dir, exist_ok=True)
    lines = pipeline.line_segmentor.segment(img)
    word_crops = []
    for line_idx, line_crop in enumerate(lines):
        words = pipeline.segmentor.segment(line_crop)
        for word_idx, (w_crop, w_box) in enumerate(words):
            word_crops.append((w_crop, w_box))
            cv.imwrite(os.path.join(save_crops_dir, f"L{line_idx:02d}_W{word_idx:02d}.png"), w_crop)

    tqdm.write(f"\n[ETAP 1] Wykryto linii: {len(lines)}, łącznie słów: {len(word_crops)}")
    tqdm.write(f"[ETAP 1] Zapisano wycinki słów do katalogu: ./{save_crops_dir}/")
    if not word_crops:
        tqdm.write("Brak wyciętych słów – przerywam diagnostykę.")
    return

    tensors_crnn = []
    tensors_caps = []

    for idx, (crop, box) in enumerate(word_crops):
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        if gray.shape[0] < 2 or gray.shape[1] < 2:
            continue

        img_resized = ImagePreprocessor.process_for_crnn(gray, target_h=64, target_w=None)
        t_crnn = ImagePreprocessor.normalize_crnn_input(img_resized).unsqueeze(0)
        tensors_crnn.append(t_crnn)

        _, img_bin = cv.threshold(img_resized, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
        caps_ready = ImagePreprocessor.standardize_ink_thickness(img_bin, target_thickness=3)
        t_caps = (torch.from_numpy(caps_ready).float().unsqueeze(0) / 255.0 - 0.5) / 0.5
        tensors_caps.append(t_caps)

        if idx == 0:
            border_mean = float(np.mean([img_resized[0, :].mean(), img_resized[-1, :].mean()]))
            center_mean = float(img_resized[16:48, :].mean())
            tqdm.write(f"[ETAP 1] Słowo #0 img_resized: shape={img_resized.shape}, "
                f"jasność_ramki={border_mean:.1f}, jasność_środka={center_mean:.1f} "
                f"({'tło jasne, tekst ciemny' if border_mean > center_mean else 'tło ciemne, tekst jasny'})")
            tqdm.write(f"[ETAP 1] Słowo #0 tensor CRNN: min={t_crnn.min().item():.2f}, "
                f"max={t_crnn.max().item():.2f}, mean={t_crnn.mean().item():.2f}")

    saved_ort = pipeline.ort_session
    pipeline.ort_session = None

    pure_crnn_words = []
    crnn_caps_words = []

    tqdm.write(f"\n[ETAP 2 & 3] Porównanie słowo po słowie (pierwsze {min(max_words_to_print, len(tensors_crnn))} słów):")
    tqdm.write(f"{'IDX':<4} | {'CZYSTY CRNN (PyTorch)':<24} | {'CRNN + CAPSNET':<24} | {'NIEPEWNE?'}")
    tqdm.write(str("-" * 72))
    for i, (t_crnn, t_caps) in enumerate(zip(tensors_crnn, tensors_caps)):
        meta = pipeline.predict_single_word_refinement(t_crnn.squeeze(0), t_caps.squeeze(0))
        w_crnn = meta.get("crnn_result", "")
        w_caps = meta.get("capsnet_result", "")
        has_unc = meta.get("has_uncertainty", False)

        pure_crnn_words.append(w_crnn)
        crnn_caps_words.append(w_caps)

        if i < max_words_to_print:
            tqdm.write(f"{i:<4} | {w_crnn:<24} | {w_caps:<24} | {has_unc}")
    tqdm.write("\n--- PODSUMOWANIE TEKSTU PO KOLEJNYCH ETAPACH ---")
    tqdm.write(f"[ETAP 2 - Czysty CRNN PyTorch]: {' '.join(pure_crnn_words)}")
    tqdm.write(f"[ETAP 3 - CRNN + CapsNet]:      {' '.join(crnn_caps_words)}")
    if saved_ort is not None:
        pipeline.ort_session = saved_ort
        onnx_batch_meta = pipeline.predict_batch(tensors_crnn, tensors_caps)
        onnx_crnn_words = [m.get("crnn_result", "") for m in onnx_batch_meta]
        tqdm.write(f"[ETAP 3b - CRNN ONNX INT8]:     {' '.join(onnx_crnn_words)}")
    full_meta = pipeline.predict_page_batched(word_crops)
    final_words = [m.get("final_result", "") for m in full_meta]
    tqdm.write(f"[ETAP 4 - Final (+Transformer)]: {' '.join(final_words)}")
if __name__ == "__main__":
    inspect_pipeline_stages()

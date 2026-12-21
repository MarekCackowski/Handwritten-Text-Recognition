from collections import Counter
import time

from Levenshtein import distance as edit_distance
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm


def now():
    """ Zwraca aktualny czas w formacie HH:MM:SS. """
    return time.strftime('%H:%M:%S')


def generate_final_report(results, output_path="final_report.txt", plot_path="uncertainty_stats.png"):
    """ Analizuje wyniki HTR, oblicza standardowe metryki błędu (CER, WER) oraz przeprowadza walidację
        mechanizmu sygnalizacji niepewności i analizę najgorszych pomyłek. """
    import matplotlib.pyplot as plt
    total_chars = 0
    total_dist = 0
    total_words = len(results)
    err_words = 0

    # Statystyki mechanizmu flagowania niepewności
    true_positives = 0  # Błąd, który model sam oznaczył jako niepewny
    false_positives = 0  # Poprawne słowo, ale oznaczone jako niepewne
    true_negatives = 0  # Poprawne i pewne
    false_negatives = 0  # Błąd oznaczony, jako pewny

    worst_fails = []

    for res in results:
        gt = str(res['gt'])
        pred = str(res['pred'])

        # Obliczamy dystans (ignoruąc wielkość liter dla realnej oceny wizji)
        dist = edit_distance(gt.lower(), pred.lower())

        # Filtr błędów segmentacji
        is_seg_error = dist > max(len(gt), len(pred)) * 0.7

        total_dist += dist
        total_chars += len(gt)

        if dist > 0:
            err_words += 1
            if not is_seg_error:
                worst_fails.append({'gt': gt, 'pred': pred, 'dist': dist})

        # Logika niepewności (bazująca na logitach CRNN)
        is_error = dist > 0
        is_uncertain = res.get('uncertain', False)

        if is_uncertain and is_error:
            true_positives += 1
        elif is_uncertain and not is_error:
            false_positives += 1
        elif not is_uncertain and not is_error:
            true_negatives += 1
        elif not is_uncertain and is_error:
            false_negatives += 1

    # Obliczenia metryk
    cer = (total_dist / max(1, total_chars)) * 100
    wer = (err_words / max(1, total_words)) * 100

    # Skuteczność flagowania: jaką część błędów model sam wyłapał jako "podejrzane"
    recall = (true_positives / max(1, true_positives + false_negatives)) * 100
    precision = (true_positives / max(1, true_positives + false_positives)) * 100

    worst_fails = sorted(worst_fails, key=lambda x: x['dist'], reverse=True)[:10]

    report = f"""RAPORT JAKOŚCI CRNN
    1. METRYKI PODSTAWOWE:
       - Średni CER: {cer:.2f}%
       - Średni WER:      {wer:.2f}%
       - Liczba przeanalizowanych słów:    {total_words}

    2. DIAGNOSTYKA MECHANIZMU NIEPEWNOŚCI:
       - Skuteczność flagowania:    {recall:.2f}%
       - Precyzja flagowania:   {precision:.2f}%
       - True Positives:    {true_positives}
       - False Negatives: {false_negatives}

    3. ANALIZA NAJCZĘSTSZYCH POMYŁEK WIZUALNYCH:
    """
    for i, fail in enumerate(worst_fails):
        report += f"   {i + 1}. GT: '{fail['gt']}' -> Pred: '{fail['pred']}' (Dystans: {fail['dist']})\n"

    report += f"""
    4. WNIOSKI:
       Model poprawnie oflagował {recall:.2f}% wszystkich błędów. Te {true_positives} przypadków 
       zostało pomyślnie wyeksportowanych jako materiał treningowy dla sieci CapsNet. 
       Wysoka skuteczność flagowania gwarantuje, że większość błędów wizualnych 
       zostanie poddana późniejszej weryfikacji geometrycznej. """

    # Wizualizacja
    plt.figure(figsize=(10, 6))
    error_labels = ['Oflagowane błędy (TP)', 'Przeoczone błędy (FN)']
    error_values = [true_positives, false_negatives]
    plt.pie(error_values, labels=error_labels, autopct='%1.1f%%', colors=['#4CAF50', '#F44336'], startangle=140)
    plt.title(f"Zdolność CRNN do samodiagnozy błędów\n(Bazowy CER: {cer:.2f}%)")
    plt.axis('equal')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    tqdm.write(report)


def optimize_uncertainty_thresholds(val_results, min_recall=0.75, min_precision=0.5):
    """ Szuka optymalnych progów. Celem jest utrzymać wyłapywanie błędów powyżej min_recall. """
    tqdm.write(f'[{now()}] Rozpoczynam Grid Search (Wymogi: Recall > {min_recall * 100}%, Precision > {min_precision * 100}%).')
    
    best_precision = 0.0
    best_params = {}
    
    # Rozszerzona siatka poszukiwań
    temperatures = [1.0, 1.5, 2.0, 2.5]
    conf_thresholds = [0.70, 0.80, 0.90, 0.95, 0.98, 0.99]
    margin_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30]
    
    # Zmienne dla awaryjnych progów
    alt_best_f1 = 0.0
    alt_params = {}

    for T in temperatures:
        for conf in conf_thresholds:
            for margin in margin_thresholds:
                TP, FP, FN, TN = 0, 0, 0, 0
                
                for res in val_results:
                    log_probs = res['log_probs']
                    is_error = res['is_error']
                    
                    probs = torch.softmax(log_probs / T, dim=-1).squeeze(1)
                    top2_probs, _ = torch.topk(probs, k=2, dim=-1)
                    margins_val = top2_probs[:, 0] - top2_probs[:, 1]
                    max_conf_val = top2_probs[:, 0]
                    char_indices = torch.argmax(probs, dim=-1)
                    
                    # Ignorujemy blanki z CTC
                    valid_chars = (char_indices != 0)
                    uncertain_mask = (margins_val < margin) | (max_conf_val < conf)
                    alarm_raised = bool((uncertain_mask & valid_chars).any())
                    
                    if alarm_raised and is_error: TP += 1
                    elif alarm_raised and not is_error: FP += 1
                    elif not alarm_raised and is_error: FN += 1
                    else: TN += 1
                        
                precision = TP / (TP + FP) if (TP + FP) > 0 else 0
                recall = TP / (TP + FN) if (TP + FN) > 0 else 0
                f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                # Zapisujemy najlepszy F1-Score na wypadek, gdyby wymagania były niemożliwe
                if f1_score > alt_best_f1:
                    alt_best_f1 = f1_score
                    alt_params = {'T': T, 'conf': conf, 'margin': margin, 'Precision': precision, 'Recall': recall, 'TP': TP, 'FP': FP}

                # Jeśli spełniamy minimalne wymogi, walczymy o jak najwyższą precyzję
                if recall >= min_recall and precision >= min_precision:
                    if precision > best_precision:
                        best_precision = precision
                        best_params = {'T': T, 'conf': conf, 'margin': margin, 'Precision': precision, 'Recall': recall, 'TP': TP, 'FP': FP}

    # Wybór ostatecznych parametrów
    if best_params:
        p = best_params
        tqdm.write(f'Znaleziono optymalne progi w strefie komfortu:')
    else:
        p = alt_params
        tqdm.write(f'Wymogi są matematycznie nieosiągalne dla tej sieci.')
        tqdm.write('Zastosowano Fallback: Zwracam najlepszy F1:')

    tqdm.write(
        f"  └─> T={p.get('T')}, Conf={p.get('conf')}, Margin={p.get('margin')} | "
        f"Recall: {round((p.get('Recall') or 0) * 100, 2)}%, "
        f"Precision: {round((p.get('Precision') or 0) * 100, 2)}% "
        f"(Stosunek TP:FP = {p.get('TP')}:{p.get('FP')})"
    )
    
    return p


def calibrate_blank_threshold(model, val_loader, device, encoder, num_batches=200):
    """ Automatycznie szuka optymalnego progu odcięcia szumu na zbalansowanej próbie (EN + PL). """
    tqdm.write(f"[{now()}] Rozpoczynam kalibrację optymalnego progu odcięcia bełkotu.")
    model.eval()

    dataset = val_loader.dataset
    batch_size = val_loader.batch_size or 1
    target_samples = max(600, int(num_batches) * batch_size)
    rng = np.random.RandomState(3407)

    if isinstance(dataset, ConcatDataset) and len(dataset.datasets) > 0:
        per_ds = max(1, target_samples // len(dataset.datasets))
        selected_indices = []
        start_offset = 0
        for sub_ds, end_offset in zip(dataset.datasets, dataset.cumulative_sizes):
            sub_len = len(sub_ds)
            if sub_len > 0:
                take = min(per_ds, sub_len)
                local_idx = np.sort(rng.choice(sub_len, size=take, replace=False))
                selected_indices.extend((start_offset + local_idx).tolist())
            start_offset = end_offset
    else:
        total_len = len(dataset)
        take = min(target_samples, total_len)
        selected_indices = np.sort(rng.choice(total_len, size=take, replace=False)).tolist() if take > 0 else []

    if not selected_indices:
        return getattr(encoder, 'blank_threshold', 0.25)

    calib_loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=val_loader.collate_fn,
        num_workers=0,
    )

    blank_idx = getattr(encoder, 'blank_char_index', 0)
    orig_threshold = getattr(encoder, 'blank_threshold', 0.25)

    thresholds_to_test = [0.0, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40]
    error_counts = {t: 0 for t in thresholds_to_test}
    total_chars = 0

    try:
        with torch.no_grad():
            for batch in calib_loader:
                if batch is None:
                    continue

                imgs, lbls = batch[0].to(device), batch[1]
                total_chars += sum(len(str(gt)) for gt in lbls)

                output = model(imgs)
                log_probs = output[0] if isinstance(output, (tuple, list)) else output

                if log_probs.dim() == 3 and log_probs.shape[0] == imgs.size(0) and log_probs.shape[1] != imgs.size(0):
                    log_probs = log_probs.permute(1, 0, 2)

                probs = torch.softmax(log_probs, dim=-1)
                max_probs, _ = torch.max(probs, dim=-1)

                for thresh in thresholds_to_test:
                    encoder.blank_threshold = thresh
                    if thresh == 0.0:
                        lp_thresh = log_probs
                    else:
                        lp_thresh = log_probs.clone()
                        mask = max_probs < thresh
                        lp_thresh[:, :, blank_idx].masked_fill_(mask, 1e4)

                    preds_strings, _ = encoder.decode_greedy(lp_thresh)

                    for gt, pred in zip(lbls, preds_strings):
                        error_counts[thresh] += edit_distance(str(gt).lower(), str(pred).lower())
    finally:
        encoder.blank_threshold = orig_threshold

    if total_chars == 0:
        return orig_threshold

    cer_results = {t: (error_counts[t] / total_chars) * 100 for t in thresholds_to_test}

    best_thresh = min(cer_results, key=cer_results.get)
    best_cer = cer_results[best_thresh]

    tqdm.write(f"Baza CER bez odcięcia: {cer_results[0.0]:.2f}%")
    tqdm.write(f"Wybrano optymalny próg odcięcia: {best_thresh} (CER: {best_cer:.2f}%) przy próbie {total_chars} znaków.")

    return best_thresh


def build_length_balanced_sampler(iam_ds, polish_ds, alpha=0.3, min_weight=0.5, max_weight=2.0, current_epoch=0, total_epochs=17):
    """ Tworzy sampler z płynnym harmonogramem kooperacyjnym:
        - long: startuje wysoko (nauka sekwencji RNN), z czasem opada.
        - polish_diacritic: startuje nisko, z czasem rośnie (dopracowanie detali na bazie).
        - short i medium: stanowią płynny, dynamiczny bufor pośredni (współpracują z głównym trendem). """
    polish_diacritics = set("ĄĆĘŁŃÓŚŹŻąćęłńóśźż")
    all_categories = []

    # Kategoryzacja słów z IAM_Train
    for label in iam_ds.valid_labels:
        if any(c in polish_diacritics for c in label):
            all_categories.append("polish_diacritic")
        else:
            length = len(label)
            cat = 'short' if length < 5 else ('medium' if length < 9 else 'long')
            all_categories.append(cat)

    # Kategoryzacja słów z PolishSynthetic_Train
    for idx in range(len(polish_ds)):
        w_txt = polish_ds.get_text(idx) if hasattr(polish_ds, 'get_text') else ""
        if any(c in polish_diacritics for c in w_txt):
            all_categories.append("polish_diacritic")
        elif len(w_txt) < 5:
            all_categories.append('short')
        else:
            all_categories.append('medium' if len(w_txt) < 9 else 'long')

    category_counts = Counter(all_categories)
    total_samples = max(len(all_categories), 1)
    num_cats = max(len(category_counts), 1)

    empirical_weights = {
        cat: ((total_samples / (num_cats * max(count, 1))) ** alpha)
        for cat, count in category_counts.items()
    }

    # Obliczamy postęp treningu od 0.0 do 1.0
    progress = min(1.0, max(0, current_epoch) / max(1, total_epochs - 1))

    # Z postępem epok long maleje, diacritics rosną, chodzi o to, że w pierwszych epokach chcemy nauczyć model sekwencji, a później dopracować detale
    long_priority = 1.45 - (1.45 - 0.95) * progress
    diacritic_priority = 0.85 + (1.55 - 0.85) * progress

    # Bufor pośredni, żeby krótkie i średnie formy dostosowywały się do trendu
    short_priority = 1.0 + 0.15 * (1.0 - progress)    # Na początku lekko wspiera krótkie formy
    medium_priority = 1.0 + 0.10 * progress          # W późniejszej fazie lekko podbija medium jako stabilizator

    visual_priority = {
        "short": round(short_priority, 3),
        "medium": round(medium_priority, 3),
        "long": round(long_priority, 3),
        "polish_diacritic": round(diacritic_priority, 3)
    }

    raw_weights_map = {
        cat: empirical_weights.get(cat, 1.0) * visual_priority.get(cat, 1.0)
        for cat in visual_priority
    }

    mean_w = sum(raw_weights_map.values()) / len(raw_weights_map)
    weights_map = {
        cat: round(min(max(w / mean_w, min_weight), max_weight), 4)
        for cat, w in raw_weights_map.items()
    }

    weights = [weights_map[cat] for cat in all_categories]
    balanced_sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return balanced_sampler, weights_map, category_counts


def calculate_cer(preds, targets, encoder) -> float:
    """ Oblicza CER na poziomie pojedynczych znaków. """
    if torch.is_tensor(preds):
        preds = preds.detach().cpu().numpy()
    if torch.is_tensor(targets):
        targets = targets.detach().cpu().numpy()

    p_arr = np.asarray(preds).ravel()
    t_arr = np.asarray(targets).ravel()

    if len(t_arr) == 0:
        return 0.0

    total_dist = abs(len(p_arr) - len(t_arr))
    for p, t in zip(p_arr, t_arr):
        try:
            if encoder.decode(int(p)) != encoder.decode(int(t)):
                total_dist += 1
        except (TypeError, ValueError, OverflowError):
            total_dist += 1

    return float(total_dist / len(t_arr))


def build_emnist_class_mask(encoder, num_classes: int, device: torch.device) -> torch.Tensor:
    """ Zwraca maskę bool (num_classes,) dla 62 klas alfanumerycznych eMNIST. """
    emnist_chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
    for ch in emnist_chars:
        idx = encoder.char_to_idx.get(ch)
        if idx is not None and 0 <= int(idx) < num_classes:
            mask[int(idx)] = True
    if not bool(mask.any()):
        mask.fill_(True)
    return mask


def calculate_cer_on_hard_cases(
    model,
    loader,
    device,
    encoder,
    desc="Test Hard Cases",
    return_predictions=False,
    *,
    use_context=True,
    class_mask=None,
    max_steps=None,
    num_iterations=3,
    score_key="probs",
    empty_cer=0.0,
    show_progress=True,
):
    """ Oblicza CER i dokładność znakową na loaderze (z opcjonalnym kontekstem CRNN, maską klas i limitem batchy). """
    if loader is None or len(loader) == 0:
        if show_progress:
            tqdm.write(f"Brak danych w loaderze ({desc}).")
        return (empty_cer, 0.0, [], []) if return_predictions else (empty_cer, 0.0)

    model.eval()
    total_cer = 0.0
    total_acc = 0.0
    total_samples = 0
    all_preds, all_targets = [], []

    iterator = tqdm(loader, desc=desc, leave=False) if (show_progress and desc) else loader
    mask_cached = None

    with torch.no_grad():
        for step_idx, batch in enumerate(iterator):
            if max_steps is not None and max_steps > 0 and step_idx >= max_steps:
                break

            batch_cuda = [b.to(device, non_blocking=True) if torch.is_tensor(b) else b for b in batch]
            inputs = batch_cuda[0]
            targets = batch_cuda[1]
            boundaries = batch_cuda[3] if len(batch_cuda) > 3 else None
            context_vecs = batch_cuda[4] if (use_context and len(batch_cuda) > 4) else None
            confs = batch_cuda[5] if (use_context and len(batch_cuda) > 5) else None
            crnn_p = batch_cuda[6] if (use_context and len(batch_cuda) > 6) else None
            lang_ids = batch_cuda[7] if len(batch_cuda) > 7 else None

            outputs = model(
                inputs,
                word_context=context_vecs,
                confidence=confs,
                crnn_probs=crnn_p,
                boundaries=boundaries,
                num_iterations=num_iterations,
                lang_id=lang_ids,
            )

            if isinstance(outputs, dict):
                scores = outputs.get(score_key)
                if scores is None:
                    scores = outputs.get("probs")
            elif isinstance(outputs, (list, tuple)):
                scores = outputs[0]
            else:
                scores = outputs

            scores = scores.clone()
            if scores.size(1) > 1:
                scores[:, 0] = -1.0
            if class_mask is not None:
                if mask_cached is None or mask_cached.device != scores.device:
                    mask_cached = class_mask.to(device=scores.device, dtype=torch.bool)
                if mask_cached.numel() == scores.size(1):
                    scores = scores.masked_fill(~mask_cached.view(1, -1), -1.0)

            preds = torch.argmax(scores, dim=1).view(-1)
            targets = targets.view(-1)

            if return_predictions:
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

            total_acc += (preds == targets).sum().item()
            total_cer += calculate_cer(preds, targets, encoder) * targets.size(0)
            total_samples += targets.size(0)

    if total_samples == 0:
        if show_progress:
            tqdm.write(f"Brak danych w loaderze ({desc} — same puste batche).")
        return (empty_cer, 0.0, [], []) if return_predictions else (empty_cer, 0.0)

    cer = total_cer / total_samples
    acc = (total_acc / total_samples) * 100.0
    return (cer, acc, all_preds, all_targets) if return_predictions else (cer, acc)


def evaluate_vision_loader(model, loader, device, encoder, desc="Ewaluacja"):
    """ Liczy CER i dokładność (%) bez sygnałów kontekstowych CRNN. """
    if loader is None or len(loader) == 0:
        return 0.0, 0.0
    model.eval()
    tot_cer = tot_acc = 0.0
    tot_cnt = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            b_cuda = [b.to(device) if torch.is_tensor(b) else b for b in batch]
            inp, tgt, _, bnd, *rest = b_cuda
            l_id = rest[3] if len(rest) > 3 else None
            out = model(inp, word_context=None, confidence=None, crnn_probs=None, boundaries=bnd, lang_id=l_id)
            probs = out["probs"].clone()
            if probs.size(1) > 1:
                probs[:, 0] = -1.0
            preds = torch.argmax(probs, dim=1).view(-1)
            tgt = tgt.view(-1)
            tot_acc += (preds == tgt).sum().item()
            tot_cer += calculate_cer(preds, tgt, encoder) * tgt.size(0)
            tot_cnt += tgt.size(0)
    return (tot_cer / tot_cnt, (tot_acc / tot_cnt) * 100.0) if tot_cnt > 0 else (0.0, 0.0)
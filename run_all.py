import csv
from datetime import datetime
import json
import logging
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
import gc
from tqdm import tqdm
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

os.environ["GIT_PYTHON_REFRESH"] = "quiet"
logging.getLogger("mlflow.utils.git_utils").setLevel(logging.ERROR)

from dotenv import load_dotenv
from requests.exceptions import RequestException

try:
  import torch
except ImportError:
  torch = None

try:
  from huggingface_hub import HfApi, login
  from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
except ImportError:
  HfApi, login = None, None
  HfHubHTTPError, RepositoryNotFoundError = OSError, OSError

""" Załadowanie zmiennych środowiskowych z pliku .env (np. HF_TOKEN, HF_REPO_ID, UPLOAD_TO_HF). """
load_dotenv()


def get_optimal_workers(max_workers: int = 4, ram_per_worker_gb: float = 2.5) -> int:
    """Dobiera bezpieczną liczbę workerów DataLoadera na podstawie wolnej pamięci RAM."""
    try:
        import psutil
        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
        safe_workers = max(0, int((avail_gb - 3.0) // ram_per_worker_gb))
        return min(max_workers, safe_workers)
    except Exception:
        return min(max_workers, 2)


def smart_gpu_guard(min_free_ratio: float = 0.10, max_temp_c: int = 86) -> None:
    """Zwalnia cache VRAM tylko przy deficycie pamięci i chroni GPU przed przegrzaniem."""
    import time
    import torch
    from tqdm import tqdm

    if not torch.cuda.is_available():
        return

    free_mem, total_mem = torch.cuda.mem_get_info()
    if total_mem > 0 and (free_mem / total_mem) < min_free_ratio:
        torch.cuda.empty_cache()

    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            if temp >= max_temp_c:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] Wysoka temperatura GPU ({temp}°C) – pauza 2s dla schłodzenia.")
                time.sleep(2.0)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass


def epoch_progress_bar(iterable, total_epochs: int, stage_name: str, initial: int = 0):
  """ Zwraca licznik/pasek epok w formacie 'Epoka X/Y' dla pętli treningowych każdego modelu. """
  return tqdm(
      iterable,
      total=total_epochs,
      initial=initial,
      desc=f"{stage_name} | Epoki",
      unit="ep",
      bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
      dynamic_ncols=True,
  )


def run_step(script_name: str) -> None:
  """ Uruchamia wskazany skrypt Pythona z dopisanym PYTHONPATH i weryfikuje kod wyjścia. """
  tqdm.write(f'Uruchamianie modułu: {script_name}')
  env = os.environ.copy()
  cwd = os.getcwd()
  existing_pp = env.get('PYTHONPATH', '')
  env['PYTHONPATH'] = f'{cwd}{os.pathsep}{existing_pp}' if existing_pp else cwd

  # Użycie subprocess.run() zamiast os.system() dla lepszej kontroli i obsługi błędów
  try:
    result = subprocess.run([sys.executable, script_name], env=env)
  except (OSError, ValueError) as e:
    tqdm.write(f"Błąd uruchamiania modułu '{script_name}': {e}")
    sys.exit(1)

  # Sprawdzenie kodu wyjścia procesu i zakończenie programu w przypadku błędu
  if result.returncode != 0:
    tqdm.write(f"Moduł '{script_name}' zakończył się błędem (kod: {result.returncode}). Przerywam.")
    sys.exit(result.returncode)
  tqdm.write(f"Moduł '{script_name}' zakończył działanie pomyślnie.")


def initialize_databases_and_data():
  """ Weryfikuje środowisko PyTorch/CUDA oraz uruchamia InitDatabases.py. """
  tqdm.write('KROK 0: Weryfikacja środowiska i inicjalizacja baz oraz danych.')

  """ Sprawdzenie dostępności biblioteki PyTorch oraz akceleracji CUDA. """
  if torch is None:
    tqdm.write('Błąd: Brak wymaganych bibliotek z requirements.txt (torch).')
    sys.exit(1)

  tqdm.write(f'Wersja PyTorch: {torch.__version__}, dostępność CUDA: {torch.cuda.is_available()}')

  """ Wyszukanie i uruchomienie skryptu inicjalizującego bazy danych oraz zbiory. """
  candidates = [os.path.join('Data', 'InitDatabases.py'), 'InitDatabases.py']
  init_db_script = next((p for p in candidates if os.path.exists(p)), None)

  if init_db_script:
    run_step(init_db_script)
  else:
    tqdm.write(f'Błąd krytyczny: Nie znaleziono żadnego z plików: {candidates}')
    sys.exit(1)


def export_final_metrics(output_dir=None, readme_path='README.md'):
  """Eksportuje ostateczne metryki z MLflow do JSON, CSV, tabeli MD oraz aktualizuje README.md."""
  output_dir = output_dir or os.getenv('OUTPUT_DIR', 'output_data')
  try:
    os.makedirs(output_dir, exist_ok=True)
  except OSError as e:
    tqdm.write(f"Błąd tworzenia katalogu '{output_dir}': {e}")
    return None

  tracking_uri = os.getenv('MLFLOW_TRACKING_URI')
  if not tracking_uri:
    for uri in ('http://htr_mlflow:5000', 'http://mlflow:5000', 'http://127.0.0.1:5000'):
      try:
        urllib.request.urlopen(uri, timeout=2)
        tracking_uri = uri
        break
      except (urllib.error.URLError, TimeoutError, ValueError):
        pass
  if not tracking_uri:
    tracking_uri = 'sqlite:////app/mlruns/mlflow.db' if os.path.exists('/app/mlruns/mlflow.db') else 'http://127.0.0.1:5000'

  try:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    exported_data = {
        'exported_at': datetime.now().isoformat(timespec='seconds'),
        'tracking_uri': tracking_uri,
        'experiments': {},
    }
    summary_rows = []

    for exp in client.search_experiments():
      runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=['start_time DESC'], max_results=10)
      if not runs:
        continue
      exp_runs = [
          {
              'run_id': r.info.run_id,
              'run_name': r.info.run_name or r.info.run_id[:8],
              'status': r.info.status,
              'metrics': dict(sorted(r.data.metrics.items())),
              'params': dict(sorted(r.data.params.items())),
          }
          for r in runs
      ]
      exported_data['experiments'][exp.name] = exp_runs
      latest = (
          next((r for r in exp_runs if r['status'] == 'FINISHED' and r['metrics']), None)
          or next((r for r in exp_runs if r['metrics']), exp_runs[0])
      )
      summary_rows.append({
          'experiment': exp.name,
          'run_name': latest['run_name'],
          'status': latest['status'],
          'metrics': latest['metrics'],
      })
  except (MlflowException, RequestException, OSError, KeyError, ValueError) as e:
    tqdm.write(f"Błąd pobierania metryk z MLflow ('{tracking_uri}'): {e}")
    return None

  json_path = os.path.join(output_dir, 'final_metrics.json')
  md_path = os.path.join(output_dir, 'final_metrics_table.md')
  csv_path = os.path.join(output_dir, 'final_metrics.csv')
  metric_keys = sorted({k for row in summary_rows for k in row['metrics']})

  try:
    with open(json_path, 'w', encoding='utf-8') as f:
      json.dump(exported_data, f, ensure_ascii=False, indent=2)

    with open(md_path, 'w', encoding='utf-8') as f:
      f.write('# Ostateczne metryki kaskady HTR\n\n')
      if summary_rows:
        headers = ['Eksperyment', 'Run', 'Status'] + metric_keys
        f.write('| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join(['---'] * len(headers)) + ' |\n')
        for row in summary_rows:
          vals = [
              f"{row['metrics'][k]:.4f}" if isinstance(row['metrics'].get(k), float) else str(row['metrics'].get(k, '-'))
              for k in metric_keys
          ]
          f.write('| ' + ' | '.join([row['experiment'], row['run_name'], row['status']] + vals) + ' |\n')

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
      writer = csv.DictWriter(f, fieldnames=['experiment', 'run_name', 'status'] + metric_keys)
      writer.writeheader()
      for row in summary_rows:
        writer.writerow({'experiment': row['experiment'], 'run_name': row['run_name'], 'status': row['status'], **row['metrics']})
  except (OSError, TypeError, ValueError) as e:
    tqdm.write(f"Błąd zapisu eksportu metryk w '{output_dir}': {e}")
    return exported_data

  tqdm.write(f'Wyeksportowano metryki do: {json_path}, {md_path}, {csv_path}')

  if os.path.exists(readme_path):
    def _fmt_pct(val):
      if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return '*TBD*'
      return f'{(val * 100.0 if 0.0 <= val <= 1.0 else float(val)):.2f}%'

    def _collect_stage(exp_kws, prefixes):
      merged = {}
      for row in summary_rows:
        if any(kw in row['experiment'].lower() for kw in exp_kws):
          merged.update(row['metrics'])
        merged.update({k: v for k, v in row['metrics'].items() if any(k.lower().startswith(p) for p in prefixes)})
      lower_map = {k.lower(): v for k, v in merged.items()}

      def _pick(cands):
        for c in cands:
          if c in lower_map:
            return lower_map[c]
        return next((v for c in cands for k, v in lower_map.items() if k.endswith(c)), None)

      cer = _pick([*(f'{p}{s}' for p in prefixes for s in ('test_cer', 'val_cer', 'cer')), 'test_cer', 'val_cer', 'best_cer', 'cer'])
      wer = _pick([*(f'{p}{s}' for p in prefixes for s in ('test_wer', 'val_wer', 'wer')), 'test_wer', 'val_wer', 'best_wer', 'wer'])
      diac = _pick([*(f'{p}{s}' for p in prefixes for s in ('polish_diacritic_acc', 'diacritic_acc')), 'polish_diacritic_acc', 'pl_diacritic_acc', 'val_diacritic_acc', 'diacritic_acc'])
      return _fmt_pct(cer), _fmt_pct(wer), _fmt_pct(diac)

    try:
      s1_cer, s1_wer, s1_diac = _collect_stage(('crnn',), ('crnn_', 'stage1_'))
      s2_cer, s2_wer, s2_diac = _collect_stage(('capsnet', 'caps'), ('capsnet_', 'fusion_', 'stage2_'))
      s3_cer, s3_wer, s3_diac = _collect_stage(('transformer', 'byt5', 'cascade'), ('transformer_', 'byt5_', 'cascade_', 'final_', 'stage3_'))

      with open(readme_path, 'r', encoding='utf-8') as f:
        readme_text = f.read()

      replacements = {
          r'\|\s*\*\*Stage 1 \(Baseline\)\*\*\s*\|.*': f'| **Stage 1 (Baseline)** | `ResNet-18 + ScRN_STN + BiLSTM` | {s1_cer} | {s1_wer} | {s1_diac} | Fast word-level transcription & entropy map |',
          r'\|\s*\*\*Stage 2 \(\+ Geometry\)\*\*\s*\|.*': f'| **Stage 2 (+ Geometry)** | `CRNN + DeepCapsNet (Deep Fusion)` | {s2_cer} | {s2_wer} | {s2_diac} | Sub-character & ligature disambiguation |',
          r'\|\s*\*\*Stage 3 \(Full Cascade\)\*\*\s*\|.*': f'| **Stage 3 (Full Cascade)** | `CRNN + CapsNet + ByT5-LoRA` | {s3_cer} | {s3_wer} | {s3_diac} | Context-aware bilingual semantic correction |',
          r'\*Note: Replace `\*TBD\*` entries with final run metrics exported from the MLflow experiment summary once Stage 3 completes\.\*': f"*Note: Benchmark metrics automatically populated from MLflow experiment summary (`{exported_data['exported_at']}`).*",
      }
      for pattern, repl in replacements.items():
        readme_text = re.sub(pattern, repl, readme_text)

      with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_text)
      tqdm.write(f"Zaktualizowano '{readme_path}' (Stage 1 CER={s1_cer}, Stage 2 CER={s2_cer}, Stage 3 CER={s3_cer}).")
    except (OSError, UnicodeDecodeError, re.error, ValueError) as e:
      tqdm.write(f"Błąd aktualizacji '{readme_path}': {e}")

  return exported_data


def upload_to_hugging_face() -> None:
  """Przesyła wytrenowane wagi kaskady HTR, metryki i README.md do Hugging Face Hub."""
  if os.getenv('UPLOAD_TO_HF', 'False').lower() != 'true':
    tqdm.write('Flaga UPLOAD_TO_HF wyłączona – pomijam wysyłkę na Hugging Face.')
    return

  hf_token = os.getenv('HF_TOKEN')
  repo_id = os.getenv('HF_REPO_ID', 'StudentWAT/HCR')
  if not hf_token or HfApi is None or login is None:
    tqdm.write('Brak tokenu HF_TOKEN lub biblioteki huggingface_hub – pomijam wysyłkę.')
    return

  try:
    tqdm.write(f'Wysyłanie artefaktów HTR do repozytorium: {repo_id}')
    login(token=hf_token)
    api = HfApi()

    output_dir = os.getenv('OUTPUT_DIR', 'output_data')
    if os.path.isdir(output_dir):
      api.upload_folder(
          folder_path=output_dir,
          repo_id=repo_id,
          repo_type='model',
          commit_message='Automated upload: HTR (CRNN + CapsNet + ByT5) weights and metrics',
      )

    root_byt5_dir = 'byt5_htr_refiner_final'
    if os.path.isdir(root_byt5_dir):
      api.upload_folder(
          folder_path=root_byt5_dir,
          path_in_repo='byt5_htr_refiner_final',
          repo_id=repo_id,
          repo_type='model',
          commit_message='Upload fine-tuned ByT5 LoRA refiner weights',
      )

    if os.path.exists('README.md'):
      api.upload_file(
          path_or_fileobj='README.md',
          path_in_repo='README.md',
          repo_id=repo_id,
          repo_type='model',
          commit_message='Update README.md with latest HTR metrics',
      )

    tqdm.write(f'Pomyślnie zaktualizowano repozytorium: https://huggingface.co/{repo_id}')
  except (RepositoryNotFoundError, HfHubHTTPError, RequestException, ValueError, OSError) as e:
    tqdm.write(f"Błąd wysyłki do Hugging Face ('{repo_id}'): {e}")


def run_interactive_mode() -> None:
  """ KROK 8: Ładuje kaskadę do GPU, opcjonalnie uruchamia CLI, zwalnia VRAM i odświeża workera Celery. """
  tqdm.write('KROK 8: Ładowanie wytrenowanych modeli (CRNN -> CapsNet -> ByT5) do pamięci GPU.')
  try:
    from celery.exceptions import CeleryError
    from kombu.exceptions import KombuError
    import App.Worker as worker_module

    # Próba załadowania modeli do pamięci GPU Workera Celery
    worker_module.load_models()
  except Exception as e:
    if 'out of memory' in str(e).lower() and torch is not None and torch.cuda.is_available():
      torch.cuda.empty_cache()
    tqdm.write(f'Nie udało się załadować modeli workera ({type(e).__name__}): {e}')
    return

  # Pobranie potoku inferencyjnego z modułu workera
  pipe = worker_module.inference_pipe
  if pipe is None:
    tqdm.write('Brak załadowanych wag modeli. Pomijam tryb interaktywny.')
    return

  # Pobranie funkcji inferencji z potoku
  infer_fn = getattr(pipe, 'predict', None) or getattr(pipe, 'recognize', None) or pipe

  # Odpalanie trybu interaktywnego CLI, jeśli stdin jest terminalem
  if sys.stdin and sys.stdin.isatty():
    tqdm.write('TRYB INTERAKTYWNY: Podaj ścieżkę do obrazu (lub "q", aby zakończyć).')
    try:
      # Obsługa interaktywnego wprowadzania ścieżki do obrazu i wywołanie funkcji inferencji, w pętli aż do przerwania przez użytkownika
      while True:
        img_path = input('Ścieżka do obrazu > ').strip()
        if not img_path:
          continue
        if img_path.lower() in {'q', 'quit', 'exit'}:
          break
        if not os.path.exists(img_path):
          tqdm.write(f'Plik nie istnieje: {img_path}')
          continue

        # Wywołanie funkcji inferencji i wyświetlenie wyników
        try:
          result = infer_fn(img_path)
          if isinstance(result, dict):
            tqdm.write(f"crnn result:         {result.get('crnn', result.get('crnn_text', '-'))}")
            tqdm.write(f"crnn+capsnet result: {result.get('capsnet', result.get('refined_text', '-'))}")
            tqdm.write(f"final result:        {result.get('final', result.get('text', result))}")
          else:
            tqdm.write(f'final result: {result}')
        except Exception as e:
          if 'out of memory' in str(e).lower() and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
          tqdm.write(f'Błąd inferencji ({type(e).__name__}): {e}')
    except (KeyboardInterrupt, EOFError):
      tqdm.write('Zakończono tryb interaktywny.')

  del pipe, infer_fn
  worker_module.inference_pipe = None
  gc.collect()
  if torch is not None and torch.cuda.is_available():
    torch.cuda.empty_cache()

  try:
    active_workers = worker_module.celery_app.control.inspect(timeout=2.0).ping()
    worker_module.celery_app.send_task('worker.reload_models', ignore_result=True)
    if active_workers:
      tqdm.write('Przekazano modele do aktywnej usługi htr-worker (API: http://localhost:8000).')
    else:
      tqdm.write('Zadanie dodane do kolejki Redis, brak aktywnego workera – sprawdź: docker compose ps')
  except (CeleryError, KombuError, ConnectionError, TimeoutError, OSError) as e:
    tqdm.write(f'Błąd komunikacji z Celery/Redis ({type(e).__name__}): {e}. Wykonaj: docker compose restart htr-worker')


if __name__ == '__main__':
  try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..')) if os.path.basename(script_dir) == 'Models' else script_dir
    os.chdir(project_root)

    tqdm.write('Start orkiestratora HTR – uruchamianie potoku.')
    initialize_databases_and_data()

    # Weryfikacja obecności wymaganych skryptów i uruchomienie ich w kolejności
    required_steps = [
        os.path.join('Models', 'ResNetCRNNWordRecognition.py'),
        os.path.join('Models', 'DeepCapsNetCharRecognition.py'),
        os.path.join('Data', 'TransformerDataGeneration.py'),
        os.path.join('Models', 'TransformerDictionaryRefinement.py'),
    ]
    for rel_path in required_steps:
      script_path = os.path.join(project_root, rel_path)
      if not os.path.exists(script_path):
        tqdm.write(f'Brak wymaganego pliku: {rel_path}')
        sys.exit(1)
      run_step(script_path)

    # Uruchomienie opcjonalnych kroków analitycznych, jeśli istnieją
    optional_steps = [
        ('PerformanceProfiling.py', 'Pominięto profilowanie wydajności.'),
        ('ErrorAnalysis.py', 'Pominięto generowanie heatmap błędów.'),
        ('ForceErrorAnalisis.py', 'Pominięto eksport awaryjny.'),
    ]
    for filename, skip_msg in optional_steps:
      script_path = next(
          (os.path.join(project_root, folder, filename) for folder in ('Analisis', 'Analysis', '')
           if os.path.exists(os.path.join(project_root, folder, filename))),
          None,
      )
      if script_path:
        run_step(script_path)
      else:
        tqdm.write(f'Brak pliku {filename}. {skip_msg}')

    for post_fn in (export_final_metrics, upload_to_hugging_face):
      try:
        post_fn()
      except Exception as e:
        tqdm.write(f'Ostrzeżenie w {post_fn.__name__}: {e}')

    # Na końcu uruchomienie trybu interaktywnego CLI, jeśli użytkownik nie przerwał procesu
    tqdm.write('Potok treningowy i analityczny HTR zakończony pomyślnie.')
    run_interactive_mode()

  except KeyboardInterrupt:
    tqdm.write('Przerwano przez użytkownika (Ctrl+C).')
    sys.exit(130)
  except Exception as e:
    tqdm.write(f'Błąd krytyczny orkiestratora HTR: {e}')
    sys.exit(1)
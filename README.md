# Cascaded Handwritten Text Recognition System

An advanced Handwritten Text Recognition system designed for recognizing and correcting difficult handwriting, including Polish with full diacritic support. The system utilizes a hybrid approach combining computer vision, geometric character verification, and semantic linguistic analysis. The project is optimized for training and deployment on a local machine and utilizes MLflow for experiment tracking and logging.

## System Architecture

The system processes images through a cascaded architecture, which is divided into the following integrated modules:

### Sequential Module: CRNN - Vision Baseline

Responsible for the baseline visual recognition of word images. Utilizes a ResNet-18 backbone optimized to preserve the vertical proportions of characters. Features a built-in geometric rectification network that straightens skewed text, alongside a Visual Attention module with a BiLSTM network. Outputs initial predictions along with a probability map featuring Shannon entropy and a 1024-dimensional deep context vector.

### Capsule Network: CapsNet - Ambiguity Verification

Designed to analyze uncertain regions, so-called "Dubious Regions", detected by the sequential module, training directly on character crops exported by the CRNN. Verifies edge cases, ligatures, and diacritic misclassifications. Employs a Deep Fusion mechanism combining the cleaned image crop with the 1024-dimensional context vector derived from the CRNN. Applies restorative and structural augmentations—including neighbor-fragment removal, center-of-mass alignment, adaptive stroke thickness modulation, and safe aspect-ratio stretching—to refine and stabilize thin or noisy handwriting **prior** to injecting synthetic noise and degradation, alongside reconstruction algorithms like GVFBalloonFilter, FastMorphologyFilter, and SSIM Loss to handle degraded ink.

### Language Module & Semantic Correction: Transformer

Utilizes a ByT5 model at the byte or character level fine-tuned with LoRA adapters for final semantic correction. Receives text from the vision and capsule models containing special tokens, such as the `<unc>` uncertainty tag, and reconstructs the correct word based on sentence context. Operates bilingually supporting `<pl>` and `<en>` tags, correcting both HCR errors and analyzing the probability of a word occurring within the broader context of the text line.

### Results Analysis, Experiments, & Integration

The final module aggregates metrics like CER and WER, visualizes XAI attention maps, and integrates the individual cascades into a single, seamless prediction pipeline.

## Key Features & User Interface

- **Dynamic Model Fusion:** The system analyzes the confidence of the CRNN output. If a word is deemed suspicious, the system crops the difficult characters and routes them to the CapsNet. If the vision hybrid is still uncertain, the Transformer takes over.

- **Interactive User Interface:** Within the graphical application, the system highlights all uncertain fragments, whether entire words or sub-parts, with bounding boxes. By hovering the cursor over a selected word, the user can trace the algorithm's entire decision-making process via a tooltip showing: `crnn result:` for raw sequential prediction, `crnn+capsnet result:` for the result after CapsNet verification, and `final result:` for the ultimate output after Transformer correction.

- **Explainable AI:** Employs Integrated Gradients to generate heatmaps, visually explaining which pixels the CapsNet focused on when making its decision.

- **Advanced Augmentations & Curriculum Learning:** Trains CapsNet on CRNN-exported character crops using a refinement-before-noise pipeline—first cleaning adjacent character artifacts, reinforcing thin strokes, and normalizing character proportions before dynamically increasing difficulty with synthetic noise, degraded paper, creases, ink blots, or segmentation errors like cutting through ligatures.

## Environment and Execution

The project is containerized using **Docker** and **Docker Compose** to ensure a reproducible CUDA environment alongside required infrastructure services (MongoDB, Redis, MinIO S3 storage, Celery worker, and MLflow).

**Access to the Service and Metrics:**
- **MLflow Tracking Server:** Runs on port `5000` (`http://localhost:5000` or via the `vm-app` public IP `172.189.176.192:5000`) for tracking metrics (CER, WER, Loss) and model artifacts.
- **MinIO (S3 Object Storage):** Stores datasets, trained checkpoint, and pipeline artifacts.
- **MongoDB & Redis:** Manage metadata, vocabulary indices, and asynchronous Celery task queues.

### 1. Start from Scratch (Clean Slate)

To stop existing containers, wipe previous training artifacts, logs, and cache, rebuild the local Docker image, and launch a fresh training run inside a dedicated `tmux` session (without exiting the parent shell when interrupted):

```bash
(
  cd "$(git rev-parse --show-toplevel 2>/dev/null || ([ -f run_pipeline.sh ] && pwd) || echo "$HOME/HCR")" && [ -f run_pipeline.sh ] || { echo "[ERROR] Brak run_pipeline.sh" >&2; exit 1; }
  chmod +x run_pipeline.sh battery_guard.sh 2>/dev/null || true
  bash -n run_pipeline.sh && sudo -v || exit 1
  sudo -n docker info >/dev/null 2>&1 && D=(sudo -n docker) || { docker info >/dev/null 2>&1 && D=(docker) || { echo "[ERROR] Brak dostępu do Dockera." >&2; exit 1; }; }

  mkdir -p fonts mlruns || exit 1
  [ -w fonts ] || sudo chown -R "$(id -un):$(id -gn)" fonts 2>/dev/null || true
  [ -s fonts/Caveat-Regular.ttf ] || [ ! -s "fonts/Caveat[wght].ttf" ] || mv -f "fonts/Caveat[wght].ttf" fonts/Caveat-Regular.ttf
  for p in "PatrickHand-Regular.ttf|patrickhand/PatrickHand-Regular.ttf" "Caveat-Regular.ttf|caveat/Caveat%5Bwght%5D.ttf"; do
    f="fonts/${p%%|*}"
    [ -s "$f" ] || { curl -fsSL --max-time 30 "https://raw.githubusercontent.com/google/fonts/main/ofl/${p#*|}" -o "$f.part" && od -An -tx1 -N4 "$f.part" | tr -d '[:space:]' | grep -qE '^(00010000|4f54544f|74727565|74797031)$' && chmod 644 "$f.part" && mv -f "$f.part" "$f" || { rm -f "$f.part"; echo "[WARN] Brak $f" >&2; }; }
  done

  "${D[@]}" rm -f trening_htr htr_mlflow_srv 2>/dev/null || true
  "${D[@]}" build -t htr-worker:v6 . && "${D[@]}" compose up -d --wait || exit 1

  S=trening_htr
  [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p '#S' 2>/dev/null)" = "$S" ] && S="trening_htr_$(date +%s)" || { tmux kill-session -t "=$S" 2>/dev/null && sleep 0.3 || true; }
  : > run_all.log

  E=("HTR_IN_TMUX=1" "RUN_CAPSNET_OPTUNA=${RUN_CAPSNET_OPTUNA:-1}")
  [ -n "${CVL_URL+x}" ] && E+=("CVL_URL=$CVL_URL")
  [ -n "${DOCKER_NETWORK_NAME+x}" ] && E+=("DOCKER_NETWORK_NAME=$DOCKER_NETWORK_NAME")
  ME=(); [ -n "${DOCKER_NETWORK_NAME:-}" ] && ME=(env "DOCKER_NETWORK_NAME=$DOCKER_NETWORK_NAME")

  tmux new-session -d -s "$S" -n trening -c "$PWD" env "${E[@]}" bash -c '
    [ -f .venv/bin/activate ] && . .venv/bin/activate
    set -o pipefail
    stdbuf -oL -eL bash ./run_pipeline.sh 2>&1 | tee -a run_all.log
    rc=${PIPESTATUS[0]}
    echo "Finished with exit code: $rc" | tee -a run_all.log
    exec bash
  ' || exit 1
  
  tmux new-window -t "=$S" -n mlflow -c "$PWD" ${ME[@]+"${ME[@]}"} bash -c '
    docker info >/dev/null 2>&1 && D=(docker) || D=(sudo docker)
    [ "$("${D[@]}" inspect -f "{{.State.Running}}" htr_mlflow 2>/dev/null)" = "true" ] || "${D[@]}" compose up -d mlflow 2>/dev/null || true
    if [ "$("${D[@]}" inspect -f "{{.State.Running}}" htr_mlflow 2>/dev/null)" = "true" ]; then
      "${D[@]}" logs -f htr_mlflow
    else
      [ -f .venv/bin/activate ] && . .venv/bin/activate
      if command -v mlflow >/dev/null 2>&1; then
        export MLFLOW_SERVER_ALLOWED_HOSTS="*"
        mlflow server --host 0.0.0.0 --port 5000 --allowed-hosts "*" --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
      else
        NET="$("${D[@]}" inspect -f "{{range \$k,\$v := .NetworkSettings.Networks}}{{println \$k}}{{end}}" htr_mongo 2>/dev/null | head -n1)"
        "${D[@]}" run --rm --name htr_mlflow_srv --network "${NET:-${DOCKER_NETWORK_NAME:-hcr_default}}" -p 5000:5000 -e MLFLOW_SERVER_ALLOWED_HOSTS="*" -v "$PWD:/app" -w /app htr-worker:v6 \
          mlflow server --host 0.0.0.0 --port 5000 --allowed-hosts "*" --backend-store-uri sqlite:///mlflow.db --default-artifact-root /app/mlruns
      fi
    fi
    exec bash
  ' || echo "[WARN] Nie udało się utworzyć okna mlflow." >&2

  tmux select-window -t "=$S:trening"
  [ -n "${TMUX:-}" ] && tmux switch-client -t "=$S" || tmux attach -t "=$S"
)
```

### 2. Standard Execution

To start existing containers and run the complete sequential training pipeline inside a persistent `tmux` session:

```bash
(
  PROJECT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || { [ -f "./run_pipeline.sh" ] && pwd; } || echo "$HOME/HCR")"
  cd "${PROJECT_DIR:?Nie znaleziono katalogu projektu z run_pipeline.sh}" || exit 1
  echo "[CHECK] PROJECT_DIR=$PROJECT_DIR"
  grep -q 'Wykryto strony CVL' run_pipeline.sh || { echo "[ERROR] run_pipeline.sh nie ma aktualnego ensure_datasets_ready()" >&2; exit 1; }
  INIT_DB="$(find . -maxdepth 3 \( -path './.git' -o -path './.venv' -o -path './output_data' -o -path './mlruns' -o -path './Data/cvl_pages' -o -path './Data/EMNIST' -o -name '__pycache__' \) -prune -o -type f -name 'InitDatabases.py' -print -quit 2>/dev/null || true)"
  [ -n "$INIT_DB" ] || { echo "[ERROR] Nie znaleziono InitDatabases.py w $PROJECT_DIR" >&2; exit 1; }
  echo "[CHECK] INIT_DB=$INIT_DB"
  python3 -m py_compile "$INIT_DB" && bash -n run_pipeline.sh || exit 1
  sudo -v || exit 1

  sudo docker rm -f trening_htr 2>/dev/null || true
  sudo docker network rm htr-network 2>/dev/null || true

  SESSION="trening_htr"
  if [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p '#S' 2>/dev/null || true)" = "$SESSION" ]; then
    SESSION="trening_htr_$(date +%s)"
  else
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    _i=0
    while tmux has-session -t "=$SESSION" 2>/dev/null && [ "$_i" -lt 25 ]; do
      sleep 0.2
      _i=$((_i + 1))
    done
  fi

  mkdir -p output_data
  if [ -z "${RUN_CAPSNET_OPTUNA:-}" ]; then
    if [ -f output_data/completed_optuna.flag ] || [ -f output_data/CharLevelCapsNet.pth ]; then
      RUN_CAPSNET_OPTUNA=0
    else
      RUN_CAPSNET_OPTUNA=1
    fi
  fi

  TMUX_ENV=("HTR_IN_TMUX=1" "RUN_CAPSNET_OPTUNA=${RUN_CAPSNET_OPTUNA}")
  [ -n "${CVL_URL+x}" ] && TMUX_ENV+=("CVL_URL=${CVL_URL}")
  [ -n "${DOCKER_NETWORK_NAME+x}" ] && TMUX_ENV+=("DOCKER_NETWORK_NAME=${DOCKER_NETWORK_NAME}")

  if tmux new-session -d -s "$SESSION" -n trening -c "$PROJECT_DIR" \
    env "${TMUX_ENV[@]}" bash -c 'if sudo -v; then stdbuf -oL -eL bash ./run_pipeline.sh 2>&1 | tee -a run_all.log; echo "Finished with exit code: ${PIPESTATUS[0]}" | tee -a run_all.log; else echo "Błąd: sudo -v nie powiodło się — nie uruchamiam run_pipeline.sh."; fi; exec bash'; then
    if [ -n "${TMUX:-}" ]; then
      tmux switch-client -t "=$SESSION"
    else
      tmux attach -t "=$SESSION"
    fi
  else
    echo "Błąd: nie udało się utworzyć sesji tmux: $SESSION" >&2
  fi
)
```

The orchestrator script handles database initialization and runs each training phase step by step:

1. **Data & Infrastructure Init:** `Data/InitDatabases.py`
2. **CRNN Training:** `Models/ResNetCRNNWordRecognition.py`
3. **CapsNet Training:** `Models/DeepCapsNetCharRecognition.py`
4. **Transformer Data Generation:** `Data/TransformerDataGeneration.py`
5. **Transformer Training:** `Models/TransformerDictionaryRefinement.py`

Individual scripts can also be executed independently inside the running container if a specific stage needs retraining:

```bash
PROJECT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || { [ -f "./run_pipeline.sh" ] && pwd; } || { [ -d "$HOME/HCR" ] && echo "$HOME/HCR"; } || { [ -d "$HOME/Handwritten-Text-Recognition" ] && echo "$HOME/Handwritten-Text-Recognition"; })"
cd "${PROJECT_DIR:?Nie znaleziono katalogu projektu z run_pipeline.sh}" || exit 1
docker compose --profile serve up -d --wait
# And choose what models you want to retrain:
docker compose --profile serve exec htr-api python Models/ResNetCRNNWordRecognition.py
docker compose --profile serve exec -e RUN_CAPSNET_OPTUNA=1 htr-api python Models/DeepCapsNetCharRecognition.py
docker compose --profile serve exec htr-api python Data/TransformerDataGeneration.py
docker compose --profile serve exec htr-api python Models/TransformerDictionaryRefinement.py
```

### 3. Retrain from Scratch After Code Changes (Keep Datasets)

To wipe trained model weights, checkpoints, MLflow history, and Python bytecode cache while preserving downloaded datasets, rebuild the image, and restart training cleanly:

```bash
PROJECT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || { [ -f "./run_pipeline.sh" ] && pwd; } || { [ -d "$HOME/HCR" ] && echo "$HOME/HCR"; } || { [ -d "$HOME/Handwritten-Text-Recognition" ] && echo "$HOME/Handwritten-Text-Recognition"; })"
cd "${PROJECT_DIR:?Nie znaleziono katalogu projektu z run_pipeline.sh}" || exit 1
[ -f "./run_pipeline.sh" ] || { echo "Brak run_pipeline.sh w $PROJECT_DIR"; exit 1; }
tmux kill-session -t trening_htr 2>/dev/null || true
docker rm -f trening_htr htr_mlflow_srv 2>/dev/null || true
docker compose down --remove-orphans
BACKUP_DIR="$(mktemp -d "${PROJECT_DIR%/}_backup_$(date +%Y%m%d_%H%M%S)_XXXX")" || exit 1
for target in output_data mlruns mlflow.db run_all.log battery_guard.log; do
    if [ -e "$target" ] || [ -L "$target" ]; then
        sudo mv -- "$target" "$BACKUP_DIR/" || exit 1
    fi
done
[ -z "$(ls -A "$BACKUP_DIR")" ] && rmdir "$BACKUP_DIR" || echo "Kopia poprzednich wyników: $BACKUP_DIR"
sudo rm -f -- debug_*.png
mkdir -p output_data mlruns && sudo chown -R "$(id -u):$(id -g)" output_data mlruns
sudo find . -maxdepth 3 \( -path "./.venv" -o -path "./venv" -o -path "./.git" -o -path "./Data" -o -path "./data" \) -prune -o -type f \( -name "*.pth" -o -name "*.pt" -o -name "*.onnx" -o -name "*.ckpt" \) -exec rm -f -- {} +
sudo find . \( -path "./.venv" -o -path "./venv" -o -path "./.git" \) -prune -o -type d -name "__pycache__" -prune -exec rm -rf -- {} +
docker build -t htr-worker:v6 . || exit 1
docker compose up -d --build --wait || exit 1
tmux new-session -s trening_htr -c "$PROJECT_DIR" bash -c 'if sudo -v; then (while true; do sudo -n true; sleep 60; kill -0 "$$" 2>/dev/null || exit; done) & SUDO_PID=$!; trap "kill $SUDO_PID 2>/dev/null || true" EXIT; if [ -f .venv/bin/activate ]; then source .venv/bin/activate; elif [ -f venv/bin/activate ]; then source venv/bin/activate; fi && RUN_CAPSNET_OPTUNA=0 HTR_IN_TMUX=1 bash ./run_pipeline.sh 2>&1 | tee -a run_all.log; EXIT_CODE=${PIPESTATUS[0]}; echo "Finished with exit code: $EXIT_CODE"; fi; read -p "Press Enter to close session."'
```

### 4. Post-Training Cleanup

To stop background containers, clean temporary logs and cache files, and restore default hardware power settings (GPU 60W TDP, CPU Turbo ON) after training completes:

```bash
docker compose down --remove-orphans
sudo find . \( -path "./.venv" -o -path "./.git" \) -prune -o -type d -name "__pycache__" -exec rm -rf {} +
sudo rm -f run_all.log battery_guard.log debug_*.png
sudo nvidia-smi -pl 60 2>/dev/null || true
[ -f /sys/devices/system/cpu/intel_pstate/no_turbo ] && echo 0 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo >/dev/null
```

## Technologies Used

- **PyTorch:** Models, Tensor operations, AMP
- **OpenCV, Albumentations:** Image processing, Deskewing, Augmentations
- **HuggingFace Transformers, PEFT/LoRA:** ByT5, LLM Optimization
- **MLflow:** Model lifecycle management and metric logging
- **Celery, Redis, MongoDB, MinIO:** Asynchronous task queueing, metadata, and S3 object storage
- **Docker:** Reproducible containerized CUDA execution
#!/usr/bin/env bash
set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR" || exit 1

export COMPOSE_PROGRESS=plain

# Przy samodzielnym uruchomieniu terminal tmux pozostaje interaktywny.
if [ "${HTR_IN_TMUX:-0}" != "1" ] && command -v tmux >/dev/null 2>&1; then
    if [ ! -t 0 ]; then
        echo "Błąd: uruchom z terminala albo ustaw HTR_IN_TMUX=1." >&2
        exit 1
    fi
    : > "$PROJECT_DIR/run_all.log"
    exec tmux new-session -s "htr_$$" -c "$PROJECT_DIR" bash -c '
        sudo -v || exit 1
        export HTR_IN_TMUX=1
        [ -n "$2" ] && export RUN_CAPSNET_OPTUNA="$2"
        stdbuf -oL -eL bash "$1" 2>&1 | tee -a run_all.log
        rc=${PIPESTATUS[0]}
        echo "[EXIT] kod=$rc" | tee -a run_all.log
        exec bash
    ' _ "$PROJECT_DIR/run_pipeline.sh" "${RUN_CAPSNET_OPTUNA-}"
fi

echo "[START] Sesja tmux aktywna — uruchamiam potok w $PROJECT_DIR"

load_dotenv_file() {
    local env_file="$1"
    local line=""
    [ -f "$env_file" ] || return 0

    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        case "$line" in
            ''|'#'*) continue ;;
        esac
        line="${line#export }"
        if [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
            local key="${BASH_REMATCH[1]}"
            local val="${BASH_REMATCH[2]}"
            if [[ "$val" =~ ^\"(.*)\"$ ]]; then
                val="${BASH_REMATCH[1]}"
            elif [[ "$val" =~ ^\'(.*)\'$ ]]; then
                val="${BASH_REMATCH[1]}"
            fi
            if [ -z "${!key+x}" ]; then
                export "$key=$val"
            fi
        fi
    done < "$env_file"
}

# Parametr przekazany przez skrypt startowy ma pierwszeństwo przed .env.
NETWORK_OVERRIDE="${DOCKER_NETWORK_NAME:-}"
load_dotenv_file "$PROJECT_DIR/.env"
PREFERRED_NETWORK="${NETWORK_OVERRIDE:-${DOCKER_NETWORK_NAME:-hcr_default}}"

# Jeden klient Docker dla Compose, inspekcji, startu, logów i sprzątania.
# Preferujemy ten sam daemon, który jest używany przez sudo docker w launcherze.
if sudo -n docker info >/dev/null 2>&1; then
    DOCKER_CMD=(sudo -n docker)
elif docker info >/dev/null 2>&1; then
    DOCKER_CMD=(docker)
else
    echo "[ERROR] Brak dostępu do daemona Docker. Uruchom sudo -v w tej sesji." >&2
    exit 1
fi

run_docker() {
    "${DOCKER_CMD[@]}" "$@"
}

if run_docker compose version >/dev/null 2>&1; then
    run_dc() { run_docker compose "$@"; }
else
    echo "[ERROR] Brak wtyczki docker compose obsługującej --wait." >&2
    exit 1
fi

echo "[DOCKER] Klient: ${DOCKER_CMD[*]}"
echo "[DOCKER] Preferowana sieć: $PREFERRED_NETWORK"

resolve_training_network() {
    # Wybieramy wyłącznie istniejącą sieć wspólną dla usług wymaganych przez trening.
    # Nie tworzymy pustej sieci i nie odłączamy kontenerów od Compose.
    local networks candidate service valid
    local -a common=()
    networks="$(run_docker inspect -f '{{range $k,$v := .NetworkSettings.Networks}}{{println $k}}{{end}}' htr_mongo)" || return 1
    while IFS= read -r candidate; do
        [ -n "$candidate" ] || continue
        run_docker network inspect "$candidate" >/dev/null 2>&1 || continue
        valid=1
        for service in htr_redis htr_minio; do
            if ! run_docker inspect -f '{{range $k,$v := .NetworkSettings.Networks}}{{println $k}}{{end}}' "$service" |
                grep -Fxq -- "$candidate"; then
                valid=0
                break
            fi
        done
        [ "$valid" -eq 1 ] || continue
        if [ "$candidate" = "$PREFERRED_NETWORK" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
        common+=("$candidate")
    done <<< "$networks"
    if [ "${#common[@]}" -eq 1 ]; then
        echo "[WARN] Sieć $PREFERRED_NETWORK nie pasuje do usług. Używam ${common[0]}." >&2
        printf '%s\n' "${common[0]}"
        return 0
    fi
    echo "[ERROR] Nie można jednoznacznie ustalić wspólnej sieci MongoDB, Redis i MinIO." >&2
    return 1
}

HF_TOKEN_VAL="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"

ACTIVE_LOG_PID=""
ACTIVE_CONTAINER=""
ACTIVE_HOST_PID=""
LAST_GUARD_MODE=""
LAST_GUARD_TARGET=""
SUDO_KEEPALIVE_PID=""
GUARD_SCRIPT="$PROJECT_DIR/battery_guard.sh"

ensure_host_venv() {
    local venv_dir="$PROJECT_DIR/.venv"
    if [ ! -d "$venv_dir" ]; then
        python3 -m venv "$venv_dir" || return 1
    fi
    [ -f "$venv_dir/bin/activate" ] || return 1

    # shellcheck disable=SC1091
    . "$venv_dir/bin/activate" || return 1
    if ! python -c "import cv2, torch, transformers, h5py" >/dev/null 2>&1; then
        python -m pip install --upgrade pip setuptools wheel || return 1
        pip install -r "$PROJECT_DIR/requirements.txt" || return 1
        pip install --no-deps craft-text-detector || return 1
        python -c "import cv2, torch, transformers, h5py" >/dev/null 2>&1 || return 1
    fi
}

run_guard() {
    local mode="${1:-}"
    local target="${2:-}"
    local action="${3:-step}"
    if [ -x "$GUARD_SCRIPT" ]; then
        "$GUARD_SCRIPT" "$mode" "$target" "$action"
    fi
}

cleanup() {
    local exit_code="${1:-130}"
    trap '' INT TERM PIPE

    [ -n "$ACTIVE_LOG_PID" ] && kill "$ACTIVE_LOG_PID" 2>/dev/null || true
    [ -n "$SUDO_KEEPALIVE_PID" ] && kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true

    if [ -n "$ACTIVE_HOST_PID" ]; then
        kill -CONT "$ACTIVE_HOST_PID" 2>/dev/null || true
        kill -TERM "$ACTIVE_HOST_PID" 2>/dev/null || true
    fi

    if run_docker container inspect trening_htr >/dev/null 2>&1; then
        run_docker unpause trening_htr 2>/dev/null || true
        run_docker rm -f trening_htr 2>/dev/null || true
    fi

    local guard_mode="${LAST_GUARD_MODE:-}"
    local guard_target="${LAST_GUARD_TARGET:-}"
    if [ -n "$ACTIVE_CONTAINER" ]; then
        guard_mode="docker"
        guard_target="$ACTIVE_CONTAINER"
    elif [ -n "$ACTIVE_HOST_PID" ]; then
        guard_mode="host"
        guard_target="$ACTIVE_HOST_PID"
    fi
    run_guard "$guard_mode" "$guard_target" "restore"

    if [ -n "${WORKER_SERVICES:-}" ]; then
        echo "Uruchamiam ponownie kontener inferencji ($WORKER_SERVICES)."
        # shellcheck disable=SC2086
        run_dc up -d $WORKER_SERVICES >/dev/null 2>&1 || true
    fi

    if [ "$exit_code" -eq 0 ]; then
        echo -e "\nPotok zakończony pomyślnie i przywrócono ustawienia sprzętu."
    else
        echo -e "\nPrzerwano potok (kod: ${exit_code}) i przywrócono ustawienia sprzętu."
    fi
    exit "$exit_code"
}
trap 'cleanup 130' INT TERM

ensure_fonts() {
    local fonts_dir="$PROJECT_DIR/fonts"
    mkdir -p "$fonts_dir"

    _download_font() {
        local url="$1"
        local dest="$2"
        local tmp="${dest}.part"

        [ -s "$dest" ] && return 0
        if ! command -v curl >/dev/null 2>&1; then
            echo "[WARN] Brak curl — pomijam pobieranie $(basename "$dest")." >&2
            return 0
        fi
        local magic=""
        if curl -fsSL --max-time 20 "$url" -o "$tmp" && [ -s "$tmp" ]; then
            magic="$(od -An -tx1 -N4 "$tmp" 2>/dev/null | tr -d '[:space:]' || true)"
            case "$magic" in
                00010000|4f54544f|74727565|74797031)
                    mv -f "$tmp" "$dest"
                    echo "[FONTS] Pobrano $(basename "$dest")."
                    return 0
                    ;;
            esac
        fi
        rm -f "$tmp"
        echo "Nie udało się pobrać $(basename "$dest") — używam fallbacku." >&2
    }

    _download_font \
        "https://raw.githubusercontent.com/google/fonts/main/ofl/patrickhand/PatrickHand-Regular.ttf" \
        "$fonts_dir/PatrickHand-Regular.ttf"

    # W repozytorium Google Fonts Caveat występuje zwykle jako font zmienny
    if [ ! -s "$fonts_dir/Caveat-Regular.ttf" ]; then
        if [ -s "$fonts_dir/Caveat[wght].ttf" ]; then
            if mv -f "$fonts_dir/Caveat[wght].ttf" "$fonts_dir/Caveat-Regular.ttf"; then
                echo "[FONTS] Przemianowano Caveat[wght].ttf -> Caveat-Regular.ttf."
            else
                echo "[WARN] Nie udało się przemianować Caveat[wght].ttf na Caveat-Regular.ttf." >&2
            fi
        else
            _download_font \
                "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf" \
                "$fonts_dir/Caveat-Regular.ttf"
        fi
    fi
}

run_docker_stage() {
    local stage_name="$1"
    local container_name="trening_htr"
    local host_data_dir="$PROJECT_DIR/Data"
    local network_name
    network_name="$(resolve_training_network)" || return 1

    mkdir -p "$host_data_dir"

    local gateway_ip
    gateway_ip="$(run_docker network inspect -f '{{(index .IPAM.Config 0).Gateway}}' "$network_name" 2>/dev/null)"

    local docker_mlflow_uri
    # Nazwa hosta MLflow działa tylko wtedy, gdy jest członkiem tej samej sieci.
    if [ "$(run_docker inspect -f '{{.State.Running}}' htr_mlflow 2>/dev/null)" = "true" ] &&
        run_docker inspect -f '{{range $k,$v := .NetworkSettings.Networks}}{{println $k}}{{end}}' htr_mlflow |
        grep -Fxq -- "$network_name"; then
        docker_mlflow_uri="http://htr_mlflow:5000"
    elif [ -n "$gateway_ip" ]; then
        docker_mlflow_uri="http://${gateway_ip}:5000"
    else
        echo "[ERROR] Brak adresu MLflow w sieci $network_name." >&2
        return 1
    fi

    local env_args=()
    if [ -f "$PROJECT_DIR/.env" ]; then
        env_args=(--env-file "$PROJECT_DIR/.env")
    fi

    echo -e "\n================================================================================"
    echo "[DOCKER] Etap: --stage ${stage_name} (--network $network_name, MLflow: ${docker_mlflow_uri})"
    echo "================================================================================"

    run_docker rm -f "$container_name" 2>/dev/null || true
    ACTIVE_CONTAINER="$container_name"

    if ! run_docker run -d --name "$container_name" \
        --gpus all \
        --ipc=host \
        --network "$network_name" \
        --shm-size=16gb \
        "${env_args[@]}" \
        -e PYTHONUNBUFFERED=1 \
        -e PYTHONWARNINGS="ignore::FutureWarning" \
        -e PYTHONPATH=/app \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -e OMP_NUM_THREADS=1 \
        -e MKL_NUM_THREADS=1 \
        -e OPENBLAS_NUM_THREADS=1 \
        -e NUMEXPR_NUM_THREADS=1 \
        -e OPENCV_OPENCL_DEVICE=disabled \
        -e HF_TOKEN="$HF_TOKEN_VAL" \
        -e HUGGING_FACE_HUB_TOKEN="$HF_TOKEN_VAL" \
        -e HF_HUB_VERBOSITY=error \
        -e HF_HUB_DISABLE_IMPLICIT_TOKEN=0 \
        -e MONGO_URL="mongodb://htr_mongo:27017" \
        -e REDIS_HOST="htr_redis" \
        -e REDIS_URL="redis://htr_redis:6379/0" \
        -e MINIO_URL="htr_minio:9000" \
        -e MINIO_ENDPOINT="htr_minio:9000" \
        -e BASE_DIR="/app/Data" \
        -e CVL_URL="${CVL_URL:-https://zenodo.org/records/1492267/files/cvl-database-1-1.zip?download=1}" \
        -e REQUIRE_CVL="${REQUIRE_CVL:-0}" \
        -e IAM_H5_URL="${IAM_H5_URL:-}" \
        -e OUTPUT_DIR="/app/output_data" \
        -e OUTPUT_BASE="/app/output_data" \
        -e CHECKPOINT_BASE="/app/output_data/checkpoints" \
        -e MLFLOW_TRACKING_URI="$docker_mlflow_uri" \
        -e RUN_CAPSNET_OPTUNA="${RUN_CAPSNET_OPTUNA:-0}" \
        -v "$HOME/.cache/torch:/root/.cache/torch" \
        -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
        -v "$PROJECT_DIR:/app:rw" \
        -v "$PROJECT_DIR/Data:/app/Data:rw" \
        -v "$PROJECT_DIR/mlruns:/app/output_data/mlruns:rw" \
        htr-worker:v6 \
        python3 -u -B run_all.py --stage "$stage_name" >/dev/null; then
        ACTIVE_CONTAINER=""
        return 1
    fi

    run_docker logs -f "$container_name" &
    ACTIVE_LOG_PID=$!

    local tick=0
    while [ "$(run_docker inspect -f '{{.State.Running}}' "$container_name" 2>/dev/null)" = "true" ]; do
        if [ $((tick % 15)) -eq 0 ]; then
            run_guard "docker" "$container_name" "step"
        fi
        tick=$((tick + 1))
        sleep 1
    done

    local exit_code
    exit_code="$(run_docker inspect -f '{{.State.ExitCode}}' "$container_name" 2>/dev/null)"
    if ! [[ "$exit_code" =~ ^[0-9]+$ ]]; then
        exit_code=1
    fi

    if [ -n "$ACTIVE_LOG_PID" ]; then
        kill "$ACTIVE_LOG_PID" 2>/dev/null || true
        wait "$ACTIVE_LOG_PID" 2>/dev/null || true
        ACTIVE_LOG_PID=""
    fi
    run_docker rm -f "$container_name" >/dev/null 2>&1 || true
    LAST_GUARD_MODE="docker"
    LAST_GUARD_TARGET="$container_name"
    ACTIVE_CONTAINER=""

    return "$exit_code"
}

sync_host_permissions() {
    mkdir -p "$PROJECT_DIR/Data" "$PROJECT_DIR/output_data" "$PROJECT_DIR/mlruns" 2>/dev/null || true
    sudo chown -R "$USER:$USER" "$PROJECT_DIR/Data" "$PROJECT_DIR/output_data" "$PROJECT_DIR/mlruns" 2>/dev/null || true
}

run_host_generation_stage() {
    echo -e "\n================================================================================"
    echo "[HOST] Wyjście z Dockera -> generowanie danych: Data/TransformerDataGeneration.py"
    echo "================================================================================"

    ensure_host_venv || return 1

    QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" \
    MPLBACKEND="Agg" \
    PYTHONPATH="$PROJECT_DIR" \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS="ignore::FutureWarning" \
    HTR_HOST_GEN=1 \
    MLFLOW_TRACKING_URI="http://127.0.0.1:5000" \
    BASE_DIR="$PROJECT_DIR/Data" \
    OUTPUT_BASE="$PROJECT_DIR/output_data" \
    CHECKPOINT_BASE="$PROJECT_DIR/output_data/checkpoints" \
    HTR_DATA_DIR="$PROJECT_DIR/Data/user_data" \
    HWR_CHECKPOINT_DIR="$PROJECT_DIR/output_data/checkpoints/hwr" \
    HCR_CHECKPOINT_DIR="$PROJECT_DIR/output_data/checkpoints/hcr" \
    TRANSFORMER_CHECKPOINT_DIR="$PROJECT_DIR/output_data/checkpoints/transformer/byt5_htr_refiner_final" \
    MONGO_URL="mongodb://127.0.0.1:27017" \
    REDIS_HOST="127.0.0.1" \
    REDIS_URL="redis://127.0.0.1:6379/0" \
    MINIO_URL="127.0.0.1:9000" \
    python -u -B "$PROJECT_DIR/Data/TransformerDataGeneration.py" &
    ACTIVE_HOST_PID=$!

    while kill -0 "$ACTIVE_HOST_PID" 2>/dev/null; do
        run_guard "host" "$ACTIVE_HOST_PID" "step"
        sleep 15
    done

    wait "$ACTIVE_HOST_PID"
    local exit_code=$?
    ACTIVE_HOST_PID=""

    [ "$exit_code" -ne 0 ] && return "$exit_code"

    sync_host_permissions
    if [ ! -d "$PROJECT_DIR/Data" ] || [ -z "$(ls -A "$PROJECT_DIR/Data" 2>/dev/null)" ]; then
        echo "Błąd: katalog $PROJECT_DIR/Data jest pusty po etapie generowania na hoście." >&2
        return 1
    fi

    return 0
}

ensure_datasets_ready() {
    local data_dir="$PROJECT_DIR/Data"
    local cvl_dir="$data_dir/cvl_pages"
    local emnist_dir="$data_dir/EMNIST"
    local iam_file="$data_dir/clean_dataset_processed.h5"
    local cvl_url="${CVL_URL:-https://zenodo.org/records/1492267/files/cvl-database-1-1.zip?download=1}"
    local dl_dir="" archive_path="" cand=""

    mkdir -p "$data_dir"
    if [ ! -w "$data_dir" ] || { [ -d "$cvl_dir" ] && [ ! -w "$cvl_dir" ]; }; then
        sync_host_permissions
    fi

    if [ -d "$cvl_dir" ] && [ -n "$(find "$cvl_dir" -maxdepth 3 -type f \
        \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.tif' -o -iname '*.tiff' -o -iname '*.bmp' \) \
        -size +0c -print -quit 2>/dev/null)" ]; then
        echo "[CVL] Wykryto strony CVL w $cvl_dir — pomijam pobieranie."
    else
        command -v xdg-user-dir >/dev/null 2>&1 && dl_dir="$(xdg-user-dir DOWNLOAD 2>/dev/null || true)"
        local real_home=""
        [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ] && \
            real_home="$(getent passwd "$SUDO_USER" 2>/dev/null | cut -d: -f6 || true)"
        command -v xdg-user-dir >/dev/null 2>&1 && dl_dir="$(xdg-user-dir DOWNLOAD 2>/dev/null || true)"
        for cand in \
            "$cvl_dir/cvl-database-1-1.zip" \
            "$data_dir/cvl-database-1-1.zip" \
            ${dl_dir:+"${dl_dir%/}/cvl-database-1-1.zip"} \
            ${HOME:+"${HOME%/}/Downloads/cvl-database-1-1.zip"} \
            ${HOME:+"${HOME%/}/Pobrane/cvl-database-1-1.zip"} \
            ${real_home:+"${real_home%/}/Downloads/cvl-database-1-1.zip"} \
            ${real_home:+"${real_home%/}/Pobrane/cvl-database-1-1.zip"} \
            /home/*/Downloads/cvl-database-1-1.zip \
            /home/*/Pobrane/cvl-database-1-1.zip; do
            [ -f "$cand" ] && [ -s "$cand" ] && [ -r "$cand" ] && { archive_path="$cand"; break; }
        done

        if ! python3 -u - "$cvl_url" "$cvl_dir" "$data_dir" "$archive_path" <<'PY'
import http.client, os, re, shutil, stat, sys, time, urllib.error, urllib.parse, urllib.request, zipfile

url, target_dir, data_dir, archive = sys.argv[1:5]
exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
en_ids = {1, 2, 4, 6, 7}
skip_dirs = {"words", "word", "xml", "masks", "__macosx"}
max_bytes = 10 * 1024 * 1024 * 1024
tmp_zip = os.path.join(data_dir, ".cvl_database.zip.tmp")
tmp_dir = os.path.join(data_dir, ".cvl_extract_tmp")

try:
    if archive:
        print(f"[CVL] Znaleziono lokalne archiwum: {archive}")
    else:
        if urllib.parse.urlparse(url).scheme not in ("http", "https"):
            raise ValueError(f"Nieobsługiwany schemat URL: {url}")
        print(f"[CVL] Pobieranie z {url}...")
        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_zip, "wb") as out:
                    if urllib.parse.urlparse(resp.geturl()).scheme not in ("http", "https"):
                        raise ValueError(f"Nieobsługiwany schemat po przekierowaniu: {resp.geturl()}")
                    total = 0
                    while chunk := resp.read(1024 * 1024):
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError("Przekroczono limit rozmiaru pobieranego archiwum CVL.")
                        out.write(chunk)
                archive = tmp_zip
                break
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
                if attempt == 3 or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429):
                    raise
                print(f"[WARN] Próba {attempt}/3 nieudana ({e}) — ponawiam...")
                time.sleep(5)

    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Niepoprawne archiwum ZIP: {archive}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_abs, dest_abs = os.path.abspath(tmp_dir), os.path.abspath(target_dir)

    with zipfile.ZipFile(archive, "r") as zf:
        valid = []
        for info in zf.infolist():
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                continue
            norm = info.filename.replace("\\", "/")
            parts = norm.split("/")
            if os.path.isabs(norm) or ".." in parts or (len(norm) >= 2 and norm[1] == ":"):
                continue
            dirs = {p.lower() for p in parts[:-1]}
            base = parts[-1]
            m = re.match(r"^\d+-([1-7])(?:\D|$)", base)
            if not (dirs & skip_dirs) and os.path.splitext(base)[1].lower() in exts and m and int(m.group(1)) in en_ids:
                valid.append((info, base, dirs))

        selected = [x for x in valid if "pages" in x[2]] or valid
        extracted = total = 0
        for info, base, _ in selected:
            out_path = os.path.abspath(os.path.join(tmp_abs, base))
            if os.path.commonpath([tmp_abs, out_path]) != tmp_abs or os.path.exists(out_path):
                continue
            written = 0
            with zf.open(info) as src, open(out_path, "wb") as dst:
                while chunk := src.read(1024 * 1024):
                    written += len(chunk)
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("Przekroczono limit rozmiaru rozpakowanych plików CVL.")
                    dst.write(chunk)
            if written > 0:
                extracted += 1
            else:
                os.remove(out_path)

    if extracted == 0:
        raise ValueError("Brak niepustych angielskich stron CVL w archiwum.")

    os.makedirs(dest_abs, exist_ok=True)
    for fname in os.listdir(tmp_abs):
        os.replace(os.path.join(tmp_abs, fname), os.path.join(dest_abs, fname))
    print(f"[CVL] Zapisano {extracted} angielskich stron CVL do {target_dir}.")
except Exception as e:
    print(f"[WARN] CVL niedostępny: {e}", file=sys.stderr)
    sys.exit(1)
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    if os.path.exists(tmp_zip):
        os.remove(tmp_zip)
PY
        then
            echo "[CVL] Brak stron CVL w $cvl_dir — dalszą próbę wykona InitDatabases.py (lub wrzuć ręcznie do $cvl_dir)."
            if [ "${REQUIRE_CVL:-0}" = "1" ]; then
                echo "[ERROR] REQUIRE_CVL=1, a $cvl_dir jest pusty." >&2
                return 1
            fi
        fi
    fi

    if [ -d "$emnist_dir" ] && [ -n "$(find "$emnist_dir" -maxdepth 3 -type f -size +0c -print -quit 2>/dev/null)" ]; then
        echo "[EMNIST] Wykryto zbiór EMNIST w $emnist_dir — pomijam pobieranie."
    else
        echo "[EMNIST] Brak zbioru EMNIST w $emnist_dir — pobierze go InitDatabases.py (lub wrzuć ręcznie do $emnist_dir)."
    fi

    if [ -s "$iam_file" ]; then
        echo "[IAM] Wykryto zbiór IAM w $iam_file — pomijam pobieranie."
    elif [ -n "${IAM_H5_URL:-}" ]; then
        echo "[IAM] Brak pliku IAM w $iam_file — InitDatabases.py spróbuje pobrać go z IAM_H5_URL."
    elif [ "${ENABLE_HF_DOWNLOAD:-0}" = "1" ] && [ -n "${HF_DATASET_REPO_ID:-${HF_REPO_ID:-}}" ]; then
        echo "[IAM] Brak pliku IAM w $iam_file — InitDatabases.py spróbuje pobrać go z Hugging Face."
    else
        echo "[WARN] Brak pliku IAM w $iam_file i puste IAM_H5_URL — wrzuć plik ręcznie do $iam_file lub ustaw IAM_H5_URL." >&2
    fi

    return 0
}

(
    while kill -0 "$$" 2>/dev/null; do
        sudo -n -v 2>/dev/null || true
        sleep 15
    done
) &
SUDO_KEEPALIVE_PID=$!

[ -f "$GUARD_SCRIPT" ] && chmod +x "$GUARD_SCRIPT"
run_guard "" "" "init"

WORKER_SERVICES=""
run_docker rm -f trening_htr >/dev/null 2>&1 || true
if ! (run_dc build && run_dc up -d --wait); then
    echo "Błąd: nie udało się zbudować lub uruchomić usług Docker Compose." >&2
    cleanup 1
fi

if ! TRAINING_NETWORK="$(resolve_training_network)"; then
    cleanup 1
fi
echo "[DOCKER] Wspólna sieć usług: $TRAINING_NETWORK"
PREFERRED_NETWORK="$TRAINING_NETWORK"

WORKER_SERVICES="$(run_dc config --services 2>/dev/null | grep -E 'worker' | tr '\n' ' ' | xargs || true)"
if [ -n "$WORKER_SERVICES" ]; then
    echo "[GPU] Zatrzymuję kontener inferencji ($WORKER_SERVICES) na czas treningu (ochrona VRAM)."
    # shellcheck disable=SC2086
    run_dc stop $WORKER_SERVICES >/dev/null 2>&1 || true
fi

if ! ensure_datasets_ready; then
    cleanup 1
fi
ensure_fonts

run_docker_stage "pre-gen"
STAGE_RC=$?
[ "$STAGE_RC" -ne 0 ] && cleanup "$STAGE_RC"

sync_host_permissions

run_host_generation_stage
STAGE_RC=$?
[ "$STAGE_RC" -ne 0 ] && cleanup "$STAGE_RC"

run_docker_stage "post-gen"
STAGE_RC=$?
cleanup "$STAGE_RC"
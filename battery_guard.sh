#!/usr/bin/env bash

PROJECT_DIR="$HOME/HCR"
cd "$PROJECT_DIR" || exit 1

# Odświeżenie uprawnień sudo
sudo -v || exit 1

# --- 1. TRYB MAX MOCY NA CZAS TRENINGU ---
MAX_PL=$(nvidia-smi -q -d POWER 2>/dev/null | awk '/Max Power Limit/ {print int($5); exit}')
MAX_PL=${MAX_PL:-60}
MIN_PL=$(nvidia-smi -q -d POWER 2>/dev/null | awk '/Min Power Limit/ {print int($5); exit}')
MIN_PL=${MIN_PL:-35}

echo "Ustawiam tryb pełnej wydajności (GPU: ${MAX_PL}W, Turbo Boost: ON)..."
powerprofilesctl set performance 2>/dev/null || true
[ -f /sys/devices/system/cpu/intel_pstate/no_turbo ] && echo 0 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo >/dev/null
sudo nvidia-smi -pl "$MAX_PL" >/dev/null 2>&1 || true

# Wczytanie zmiennych środowiskowych z .env
ENV_ARGS=()
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
    ENV_ARGS=(--env-file "$PROJECT_DIR/.env")
fi

HF_TOKEN_VAL="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"

docker rm -f trening_htr 2>/dev/null || true
docker compose up -d

PAUSED=0
CURRENT_PL=$MAX_PL
LOG_PID=""
CLEANED=0

# --- 2. SPRZĄTANIE I POWRÓT DO OSZCZĘDZANIA ENERGII ---
cleanup() {
    [ "$CLEANED" -eq 1 ] && return
    CLEANED=1

    echo -e "\nZatrzymywanie i przełączanie w tryb oszczędzania energii..."
    [ -n "$LOG_PID" ] && kill "$LOG_PID" 2>/dev/null || true
    docker unpause trening_htr 2>/dev/null || true
    docker rm -f trening_htr 2>/dev/null || true

    # Zatrzymanie kontenerów z docker-compose
    docker compose stop >/dev/null 2>&1 || true

    # Przywrócenie trybu maksymalnego oszczędzania energii
    sudo nvidia-smi -pl "$MIN_PL" >/dev/null 2>&1 || true
    [ -f /sys/devices/system/cpu/intel_pstate/no_turbo ] && echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo >/dev/null
    powerprofilesctl set power-saver 2>/dev/null || true
    sudo brightnessctl s 30% >/dev/null 2>&1 || true
    exit 0
}
trap cleanup INT TERM EXIT

# Uruchomienie kontenera treningowego w tle
docker run -d --rm --name trening_htr \
    --gpus all \
    --ipc=host \
    --network hcr_default \
    --shm-size=16gb \
    "${ENV_ARGS[@]}" \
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
    -e MLFLOW_TRACKING_URI="http://htr_mlflow:5000" \
    -v "$HOME/.cache/torch:/root/.cache/torch" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -v "$PROJECT_DIR:/app" \
    -v "$PROJECT_DIR/mlruns:/app/output_data/mlruns:rw" \
    htr-worker:v6 \
    python3 -B run_all.py >/dev/null

# Krótka pauza na inicjalizację kontenera, aby uniknąć race condition
sleep 1

# Podgląd logów treningu na żywo
docker logs -f trening_htr &
LOG_PID=$!

while [ "$(docker inspect -f '{{.State.Running}}' trening_htr 2>/dev/null)" == "true" ]; do
    sudo -v 2>/dev/null || true

    BAT=$(cat /sys/class/power_supply/BAT*/capacity 2>/dev/null | head -n 1)
    STATUS=$(cat /sys/class/power_supply/BAT*/status 2>/dev/null | head -n 1)

    if [[ -n "$BAT" ]]; then
        # Krytyczny poziom (<=15%) -> zamrożenie kontenera, wyłączenie Turbo i ładowanie do 45%
        if [[ "$PAUSED" -eq 0 && "$BAT" -le 15 && "$STATUS" == "Discharging" ]]; then
            echo -e "\n[BEZPIECZNIK] Bateria ${BAT}% — wstrzymuję kontener i ograniczam CPU do osiągnięcia 45%..."
            docker pause trening_htr >/dev/null
            [ -f /sys/devices/system/cpu/intel_pstate/no_turbo ] && echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo >/dev/null
            PAUSED=1

        elif [[ "$PAUSED" -eq 1 && "$BAT" -ge 45 ]]; then
            echo -e "\n[BEZPIECZNIK] Bateria naładowana do ${BAT}% — wznawiam trening!"
            sudo nvidia-smi -pl "$MIN_PL" >/dev/null 2>&1 || true
            [ -f /sys/devices/system/cpu/intel_pstate/no_turbo ] && echo 0 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo >/dev/null
            CURRENT_PL=$MIN_PL
            docker unpause trening_htr >/dev/null
            PAUSED=0

        # Ostrzegawczy poziom (<=30%) -> redukcja mocy GPU do minimum
        elif [[ "$PAUSED" -eq 0 && "$BAT" -le 30 && "$STATUS" == "Discharging" && "$CURRENT_PL" -gt "$MIN_PL" ]]; then
            echo -e "\n[BEZPIECZNIK] Bateria ${BAT}% — obniżam limit GPU do ${MIN_PL}W."
            sudo nvidia-smi -pl "$MIN_PL" >/dev/null 2>&1 || true
            CURRENT_PL=$MIN_PL

        # Powrót na zasilacz i >= 60% baterii -> powrót na pełną moc
        elif [[ "$PAUSED" -eq 0 && "$BAT" -ge 60 && "$STATUS" != "Discharging" && "$CURRENT_PL" -lt "$MAX_PL" ]]; then
            echo -e "\n[BEZPIECZNIK] Zasilanie stabilne (${BAT}%) — przywracam pełną moc GPU (${MAX_PL}W)."
            sudo nvidia-smi -pl "$MAX_PL" >/dev/null 2>&1 || true
            CURRENT_PL=$MAX_PL
        fi
    fi
    sleep 15
done
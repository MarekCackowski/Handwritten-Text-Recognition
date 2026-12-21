FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    BASE_DIR=/app/Data \
    OUTPUT_DIR=/app/output_data

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libboost-all-dev \
    libeigen3-dev \
    zlib1g-dev \
    libbz2-dev \
    liblzma-dev \
    python3-pip \
    python3-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libmagic1 \
    aria2 \
    unrar \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Najpierw ciężkie paczki PyTorch pod CUDA 11.8
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Zależności z requirements.txt przed skopiowaniem całego repozytorium (lepszy cache warstw)
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Kopiujemy resztę projektu
COPY . .

RUN mkdir -p /app/output_data /app/user_data /app/Data

EXPOSE 8000

CMD ["uvicorn", "App.Backend:app", "--host", "0.0.0.0", "--port", "8000"]
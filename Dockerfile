# TallyLane - Vehicle Counter
# Built for Hugging Face Spaces (Docker SDK), but runs anywhere Docker does.

FROM python:3.11-slim

# ffmpeg -> H.264 re-encode for browser playback
# libgl1 / libglib2.0-0 -> runtime libs opencv-python-headless still needs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the default (nano) model weights at build time so the first
# request doesn't stall on a cold download. Larger models (s/m) still
# download on first use if selected in the UI.
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

COPY . .
RUN mkdir -p data/uploads data/outputs

ENV PORT=7860
EXPOSE 7860

# Single worker: the job queue and jobs dict live in process memory, so
# multiple workers would each have their own queue and not see each
# other's jobs. --threads lets that one worker still serve concurrent
# requests (uploads, status polls) without blocking on each other.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "8", "--timeout", "0", "app:app"]

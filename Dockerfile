# Minimal CUDA/PyTorch image; consider runpod/pytorch base for best compatibility
FROM runpod/pytorch:3.10-2.3.0-12.1.1

# Avoid interactive tzdata etc.
ENV DEBIAN_FRONTEND=noninteractive

# System deps (ffmpeg for video)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copy files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default command for RunPod Serverless (queue consumer)
CMD [ "python", "-u", "rp_handler.py" ]

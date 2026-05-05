# ──────────────────────────────────────────────────────────────
# Dockerfile — PSO CNN Hyperparameter Search
# Base: TensorFlow 2.12 official GPU image
#   Python 3.8, CUDA 11.8, cuDNN 8.6
#   Compatible with RTX A4000 (Ampere, sm_86)
# ──────────────────────────────────────────────────────────────
FROM tensorflow/tensorflow:2.12.0-gpu

# Suppress interactive apt prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV TF_FORCE_GPU_ALLOW_GROWTH=true

# System deps (for matplotlib font rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Python dependencies (TF already in base image)
COPY requirements_docker.txt /tmp/requirements_docker.txt
RUN pip install --no-cache-dir -r /tmp/requirements_docker.txt

# The working directory mirrors the host path the script expects:
#   BASE = ~/project  →  /root/project inside container
WORKDIR /root/project

# Copy the scripts (data/outputs are mounted at runtime, not baked in)
COPY pso_patience100_v2.py  /root/project/pso_patience100_v2.py
COPY cuda_diagnostic.py     /root/project/cuda_diagnostic.py

# Default command: run the diagnostic first, then the main script.
# Override with docker run ... python pso_patience100_v2.py if desired.
CMD ["bash", "-c", \
     "python cuda_diagnostic.py && python -u pso_patience100_v2.py"]

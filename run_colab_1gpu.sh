#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

mkdir -p outputs checkpoints

echo "=== Colab Pro+ 1-GPU PSO Runner ==="
echo "Project dir: $PROJECT_DIR"
echo

echo "[1] GPU check"
nvidia-smi || {
  echo "ERROR: nvidia-smi cannot see a GPU."
  exit 1
}

echo
echo "[2] TensorFlow GPU check"
python - <<'PY'
import sys
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("Visible GPUs:", gpus)

if len(gpus) == 0:
    print("ERROR: TensorFlow sees 0 GPUs. Stop before PSO.")
    sys.exit(1)

for g in gpus:
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except RuntimeError:
        pass

print("OK: TensorFlow GPU visible.")
PY

echo
echo "[3] Starting PSO in background"
LOG_FILE="outputs/colab_1gpu_$(date +%F_%H%M%S).log"

STRICT_GPU=1 \
FORCE_FRESH_PSO="${FORCE_FRESH_PSO:-0}" \
PSO_PARALLEL_GPU=1 \
PSO_GPU_IDS=0 \
ENABLE_XGBOOST_GPU=0 \
RF_NJOBS=2 \
TF_FORCE_GPU_ALLOW_GROWTH=true \
nohup python -u pso_patience100_v2.py > "$LOG_FILE" 2>&1 &

PID=$!
echo "$PID" > .colab_pso.pid

echo "Started PID: $PID"
echo "Log file: $LOG_FILE"
echo
echo "Monitor with:"
echo "  tail -f $LOG_FILE"
echo
echo "Check process with:"
echo "  ps -p $PID -f"

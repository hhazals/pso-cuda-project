#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# docker_pso.sh
# Build and run the PSO container on 3× RTX A4000.
#
# USAGE:
#   chmod +x docker_pso.sh       # first time only
#
#   ./docker_pso.sh              # build (if needed) + run foreground
#   ./docker_pso.sh --bg         # build + run in background (nohup style)
#   ./docker_pso.sh --fresh      # force fresh PSO (ignore checkpoint)
#   ./docker_pso.sh --diag       # run cuda_diagnostic.py only
#   ./docker_pso.sh --build      # rebuild image without running
#   ./docker_pso.sh --logs       # tail the latest log file
#   ./docker_pso.sh --stop       # stop the running container
#   ./docker_pso.sh --shell      # open an interactive bash shell inside
#
# ENV OVERRIDES (pass before the script):
#   STRICT_GPU=1        ./docker_pso.sh --bg
#   PSO_GPU_IDS=0,1     ./docker_pso.sh --bg
#   FORCE_FRESH_PSO=1   ./docker_pso.sh
# ──────────────────────────────────────────────────────────────

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────
IMAGE_NAME="pso_cnn_gpu"
CONTAINER_NAME="pso_run"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUTS_DIR="${PROJECT_DIR}/outputs"
CHECKPOINTS_DIR="${PROJECT_DIR}/checkpoints"

# Environment knobs (can be overridden from caller's env)
: "${STRICT_GPU:=1}"
: "${FORCE_FRESH_PSO:=0}"
: "${PSO_PARALLEL_GPU:=1}"
: "${PSO_GPU_IDS:=0,1,2}"
: "${ENABLE_XGBOOST_GPU:=0}"
: "${RF_NJOBS:=2}"

# ── Helpers ────────────────────────────────────────────────────
log()  { echo "[docker_pso] $*"; }
die()  { echo "[docker_pso] ERROR: $*" >&2; exit 1; }
need() { command -v "$1" &>/dev/null || die "'$1' not found — install it first."; }

need docker
need nvidia-smi

mkdir -p "${OUTPUTS_DIR}" "${CHECKPOINTS_DIR}"

# ── Check NVIDIA Container Toolkit ────────────────────────────
if ! docker info 2>/dev/null | grep -q "Runtimes.*nvidia"; then
    log "WARNING: nvidia runtime not listed in 'docker info'."
    log "Install NVIDIA Container Toolkit:"
    log "  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
    log "  sudo apt-get install -y nvidia-container-toolkit"
    log "  sudo systemctl restart docker"
    log "Continuing anyway — 'docker run --gpus all' may still work."
fi

# ── Build image ────────────────────────────────────────────────
build_image() {
    log "Building image '${IMAGE_NAME}'…"
    docker build \
        --tag "${IMAGE_NAME}" \
        --file "${PROJECT_DIR}/Dockerfile" \
        "${PROJECT_DIR}"
    log "Image '${IMAGE_NAME}' ready."
}

image_exists() {
    docker image inspect "${IMAGE_NAME}" &>/dev/null
}

# ── Common docker run flags ────────────────────────────────────
# --gpus all          : expose all 3 RTX A4000s to the container
# --shm-size 8g       : shared memory for multiprocessing spawn workers
# --ulimit memlock=-1 : allow pinned (locked) GPU memory
# --rm                : remove container when it exits
# -v mounts           : data + outputs + checkpoints shared with host
common_run_flags() {
    echo \
        --gpus all \
        --shm-size 8g \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        --name "${CONTAINER_NAME}" \
        -v "${PROJECT_DIR}:/root/project" \
        -e STRICT_GPU="${STRICT_GPU}" \
        -e FORCE_FRESH_PSO="${FORCE_FRESH_PSO}" \
        -e PSO_PARALLEL_GPU="${PSO_PARALLEL_GPU}" \
        -e PSO_GPU_IDS="${PSO_GPU_IDS}" \
        -e ENABLE_XGBOOST_GPU="${ENABLE_XGBOOST_GPU}" \
        -e RF_NJOBS="${RF_NJOBS}"
}

# ── Stop any existing container with the same name ────────────
stop_existing() {
    if docker ps -q --filter "name=${CONTAINER_NAME}" | grep -q .; then
        log "Stopping existing container '${CONTAINER_NAME}'…"
        docker stop "${CONTAINER_NAME}" || true
    fi
    docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
}

# ── Argument dispatch ──────────────────────────────────────────
MODE="${1:---fg}"

case "${MODE}" in

    --build)
        build_image
        ;;

    --diag)
        image_exists || build_image
        stop_existing
        log "Running CUDA diagnostic…"
        # shellcheck disable=SC2046
        docker run --rm $(common_run_flags) \
            "${IMAGE_NAME}" \
            python cuda_diagnostic.py
        ;;

    --fg|"")
        image_exists || build_image
        stop_existing
        LOG_FILE="${OUTPUTS_DIR}/run_$(date +%F_%H%M%S).log"
        log "Starting PSO in FOREGROUND — Ctrl+C to stop."
        log "Env: STRICT_GPU=${STRICT_GPU} FORCE_FRESH_PSO=${FORCE_FRESH_PSO} PSO_GPU_IDS=${PSO_GPU_IDS}"
        # shellcheck disable=SC2046
        docker run --rm $(common_run_flags) \
            "${IMAGE_NAME}" \
            python -u pso_patience100_v2.py \
            2>&1 | tee "${LOG_FILE}"
        ;;

    --bg)
        image_exists || build_image
        stop_existing
        LOG_FILE="${OUTPUTS_DIR}/run_$(date +%F_%H%M%S).log"
        log "Starting PSO in BACKGROUND."
        log "Env: STRICT_GPU=${STRICT_GPU} FORCE_FRESH_PSO=${FORCE_FRESH_PSO} PSO_GPU_IDS=${PSO_GPU_IDS}"
        log "Log: ${LOG_FILE}"
        # shellcheck disable=SC2046
        nohup docker run --rm $(common_run_flags) \
            "${IMAGE_NAME}" \
            python -u pso_patience100_v2.py \
            > "${LOG_FILE}" 2>&1 &
        BG_PID=$!
        echo "${BG_PID}" > "${PROJECT_DIR}/.docker_pso.pid"
        log "Background PID: ${BG_PID}"
        log "Tail log with:  ./docker_pso.sh --logs"
        log "Stop with:      ./docker_pso.sh --stop"
        ;;

    --fresh)
        FORCE_FRESH_PSO=1
        image_exists || build_image
        stop_existing
        LOG_FILE="${OUTPUTS_DIR}/fresh_$(date +%F_%H%M%S).log"
        log "Starting FRESH PSO run in background (checkpoint ignored)."
        # shellcheck disable=SC2046
        nohup docker run --rm $(common_run_flags) \
            -e FORCE_FRESH_PSO=1 \
            "${IMAGE_NAME}" \
            python -u pso_patience100_v2.py \
            > "${LOG_FILE}" 2>&1 &
        BG_PID=$!
        echo "${BG_PID}" > "${PROJECT_DIR}/.docker_pso.pid"
        log "PID: ${BG_PID}  Log: ${LOG_FILE}"
        ;;

    --logs)
        LATEST_LOG=$(ls -t "${OUTPUTS_DIR}"/run_*.log 2>/dev/null | head -1 || true)
        if [ -z "${LATEST_LOG}" ]; then
            die "No log files found in ${OUTPUTS_DIR}/"
        fi
        log "Tailing: ${LATEST_LOG}"
        tail -f "${LATEST_LOG}"
        ;;

    --stop)
        log "Stopping container '${CONTAINER_NAME}'…"
        docker stop "${CONTAINER_NAME}" 2>/dev/null || log "Container not running."
        docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
        if [ -f "${PROJECT_DIR}/.docker_pso.pid" ]; then
            BG_PID=$(cat "${PROJECT_DIR}/.docker_pso.pid")
            kill "${BG_PID}" 2>/dev/null || true
            rm -f "${PROJECT_DIR}/.docker_pso.pid"
            log "Killed background PID ${BG_PID}."
        fi
        log "Done."
        ;;

    --shell)
        image_exists || build_image
        log "Opening interactive shell inside container…"
        # shellcheck disable=SC2046
        docker run -it --rm $(common_run_flags) \
            "${IMAGE_NAME}" \
            bash
        ;;

    --help|-h)
        grep '^#' "${BASH_SOURCE[0]}" | grep -v '^#!/' | sed 's/^# //'
        ;;

    *)
        die "Unknown option '${MODE}'. Run ./docker_pso.sh --help"
        ;;
esac

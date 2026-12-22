#!/usr/bin/env bash
# GigaLearn-CUDA Linux GPU server bootstrap.
#
# Supports Ubuntu 22.04/24.04 with 1..N NVIDIA GPUs (presets default to sm_89; override
# CMAKE_CUDA_ARCHITECTURES for other GPU architectures if needed).
# Installs system packages, CUDA Toolkit 13.4
# (unless nvcc is already present), a Python venv with nanobind/numpy/pytest/rrrocket,
# LibTorch 2.16.0+cu134, the sibling ../RocketSim checkout, then configures, builds, and
# runs CTest + Python tests. Safe to re-run.
#
# Usage:
#   bash tools/setup_linux_server.sh [options]
# Options:
#   --gpus N           Override GPU count detection (1..N)
#   --nccl             Force GIGALEARN_ENABLE_NCCL=ON
#   --no-nccl          Force GIGALEARN_ENABLE_NCCL=OFF
#   --skip-apt         Skip apt-get install of system packages
#   --skip-cuda        Do not install CUDA Toolkit even if nvcc is missing
#   --skip-libtorch    Do not download LibTorch
#   --skip-rrrocket    Do not install rrrocket
#   --skip-build       Only prepare the environment (venv, LibTorch, sources)
#   -h, --help         Show this help

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_ROOT="$(cd "${REPO_DIR}/.." && pwd)"
LIBTORCH_DIR="${LIBTORCH_DIR:-$HOME/libtorch-cu134}"
LIBTORCH_URL="${LIBTORCH_URL:-https://download.pytorch.org/libtorch/cu134/libtorch-shared-with-deps-2.16.0%2Bcu134.zip}"
ROCKETSIM_URL="${ROCKETSIM_URL:-https://github.com/BLMChoosen/RocketSim-CUDA.git}"
RRROCKET_URL="${RRROCKET_URL:-https://github.com/nickbabcock/rrrocket/releases/download/v0.11.9/rrrocket-0.11.9-x86_64-unknown-linux-musl.tar.gz}"
VENV_DIR="${VENV_DIR:-$HOME/.venvs/gigalearn}"
GPU_COUNT=""
NCCL_MODE="auto"
SKIP_APT=0
SKIP_CUDA=0
SKIP_LIBTORCH=0
SKIP_RRROCKET=0
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) GPU_COUNT="${2:?--gpus requires a number}"; shift 2 ;;
        --nccl) NCCL_MODE="on"; shift ;;
        --no-nccl) NCCL_MODE="off"; shift ;;
        --skip-apt) SKIP_APT=1; shift ;;
        --skip-cuda) SKIP_CUDA=1; shift ;;
        --skip-libtorch) SKIP_LIBTORCH=1; shift ;;
        --skip-rrrocket) SKIP_RRROCKET=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1 (use --help)" >&2; exit 2 ;;
    esac
done

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
    SUDO="sudo"
fi

log() { printf '\n[GigaLearn setup] %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. System packages
# ---------------------------------------------------------------------------
if [[ "${SKIP_APT}" -eq 0 ]]; then
    log "Installing system packages"
    ${SUDO} apt-get update
    ${SUDO} apt-get install -y --no-install-recommends \
        build-essential git cmake ninja-build python3 python3-pip python3-venv \
        unzip wget pkg-config curl ca-certificates
    # NCCL is optional for single-GPU deployments; do not fail the script if apt lacks it.
    # Cloud CUDA images may already ship held libnccl packages, so only install when missing.
    if ! dpkg -s libnccl-dev >/dev/null 2>&1 || ! dpkg -s libnccl2 >/dev/null 2>&1; then
        ${SUDO} apt-get install -y --no-install-recommends software-properties-common >/dev/null 2>&1 || true
        ${SUDO} add-apt-repository -y universe >/dev/null 2>&1 || true
        ${SUDO} apt-get update
        if ! ${SUDO} apt-get install -y --no-install-recommends libnccl2 libnccl-dev; then
            echo "WARNING: libnccl2/libnccl-dev unavailable; multi-GPU NCCL builds will need manual install." >&2
        fi
    fi
fi

# ---------------------------------------------------------------------------
# 2. CUDA Toolkit 13.4 (only if nvcc is missing)
# ---------------------------------------------------------------------------
if ! command -v nvcc >/dev/null 2>&1; then
    if [[ "${SKIP_CUDA}" -eq 1 ]]; then
        echo "ERROR: nvcc not found and --skip-cuda was passed." >&2
        exit 1
    fi
    log "Installing CUDA Toolkit 13.4 from NVIDIA apt repository"
    UBUNTU_ID="$(. /etc/os-release && echo "${VERSION_ID//./}")"
    KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBUNTU_ID}/x86_64/cuda-keyring_1.1-1_all.deb"
    curl -fL "${KEYRING_URL}" -o /tmp/cuda-keyring.deb
    ${SUDO} dpkg -i /tmp/cuda-keyring.deb
    rm -f /tmp/cuda-keyring.deb
    ${SUDO} apt-get update
    ${SUDO} apt-get install -y cuda-toolkit-13-4
    export CUDA_HOME=/usr/local/cuda-13.4
    export PATH="${CUDA_HOME}/bin:${PATH}"
fi
if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc still unavailable after setup." >&2
    exit 1
fi
log "Using $(nvcc --version | tail -n 1)"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

# ---------------------------------------------------------------------------
# 3. Python venv + tools (nanobind for RocketSim, numpy for prepare_replays.py)
# ---------------------------------------------------------------------------
log "Preparing Python venv at ${VENV_DIR}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"
python -m pip install --quiet --upgrade pip wheel
python -m pip install --quiet nanobind numpy pytest

if [[ "${SKIP_RRROCKET}" -eq 0 && ! -x "${VENV_DIR}/bin/rrrocket" ]]; then
    log "Installing rrrocket (replay parser) into ${VENV_DIR}/bin"
    curl -fL "${RRROCKET_URL}" -o /tmp/rrrocket.tar.gz
    tar -xzf /tmp/rrrocket.tar.gz -C /tmp
    install -m 0755 /tmp/rrrocket-0.11.9-x86_64-unknown-linux-musl/rrrocket "${VENV_DIR}/bin/rrrocket"
    rm -rf /tmp/rrrocket.tar.gz /tmp/rrrocket-0.11.9-x86_64-unknown-linux-musl
fi

# ---------------------------------------------------------------------------
# 4. Sibling RocketSim-CUDA (read-only oracle for physics)
# ---------------------------------------------------------------------------
if [[ ! -f "${WORK_ROOT}/RocketSim/CMakeLists.txt" ]]; then
    log "Cloning RocketSim-CUDA into ${WORK_ROOT}/RocketSim"
    git clone --depth 1 "${ROCKETSIM_URL}" "${WORK_ROOT}/RocketSim"
else
    log "Sibling RocketSim already present at ${WORK_ROOT}/RocketSim"
fi

# ---------------------------------------------------------------------------
# 5. LibTorch 2.16.0+cu134
# ---------------------------------------------------------------------------
if [[ "${SKIP_LIBTORCH}" -eq 0 && ! -f "${LIBTORCH_DIR}/share/cmake/Torch/TorchConfig.cmake" ]]; then
    log "Downloading LibTorch 2.16.0+cu134 (~2.0 GB) to ${LIBTORCH_DIR}"
    mkdir -p "$(dirname "${LIBTORCH_DIR}")"
    TMP_ZIP="$(mktemp /tmp/libtorch-cu134.XXXXXX.zip)"
    TMP_EXTRACT="$(mktemp -d /tmp/libtorch-extract.XXXXXX)"
    curl -fL "${LIBTORCH_URL}" -o "${TMP_ZIP}"
    unzip -q "${TMP_ZIP}" -d "${TMP_EXTRACT}"
    rm -f "${TMP_ZIP}"
    rm -rf "${LIBTORCH_DIR}"
    mv "${TMP_EXTRACT}/libtorch" "${LIBTORCH_DIR}"
    rm -rf "${TMP_EXTRACT}"
else
    log "Using LibTorch at ${LIBTORCH_DIR}"
fi

export LIBTORCH="${LIBTORCH_DIR}"
export LD_LIBRARY_PATH="${LIBTORCH_DIR}/lib:${LD_LIBRARY_PATH:-}"

# ---------------------------------------------------------------------------
# 6. GPU count -> NCCL mode -> configure / build / test
# ---------------------------------------------------------------------------
if [[ -z "${GPU_COUNT}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
    fi
    [[ -n "${GPU_COUNT}" && "${GPU_COUNT}" -ge 1 ]] || GPU_COUNT=1
fi
if [[ "${NCCL_MODE}" == "auto" ]]; then
    if [[ "${GPU_COUNT}" -gt 1 ]]; then NCCL_MODE="on"; else NCCL_MODE="off"; fi
fi
if [[ "${NCCL_MODE}" == "on" ]]; then NCCL_CMAKE="ON"; else NCCL_CMAKE="OFF"; fi

log "Detected GPUs: ${GPU_COUNT}; NCCL build: ${NCCL_CMAKE}"

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    cd "${REPO_DIR}"
    log "Configuring and building linux-x64-ninja-release (TORCH=OFF)"
    cmake --preset linux-x64-ninja-release
    cmake --build --preset linux-x64-ninja-release -j"$(nproc)"
    log "Running CTest (TORCH=OFF)"
    ctest --preset linux-x64-ninja-release --output-on-failure

    log "Configuring and building linux-x64-ninja-release-torch (TORCH=ON, NCCL=${NCCL_CMAKE})"
    cmake --preset linux-x64-ninja-release-torch \
        -DCMAKE_PREFIX_PATH="${LIBTORCH_DIR}" \
        -DGIGALEARN_ENABLE_NCCL="${NCCL_CMAKE}"
    cmake --build --preset linux-x64-ninja-release-torch -j"$(nproc)"
    log "Running CTest (TORCH=ON)"
    ctest --preset linux-x64-ninja-release-torch --output-on-failure

    log "Running Python tool tests"
    python -m pytest tests/python -q
fi

log "Done."
cat <<EOF
Next steps:
  source "${VENV_DIR}/bin/activate"
  export LIBTORCH="${LIBTORCH_DIR}"
  export LD_LIBRARY_PATH="\${LIBTORCH}/lib:\${LD_LIBRARY_PATH:-}"
  cd "${REPO_DIR}"
  # Single GPU:
  ./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 --cuda-graph --amp bf16 --config docs/example_config.json
  # Multi-GPU: see docs/DEPLOY_LINUX_MULTIGPU.md section 7 (--world-size ${GPU_COUNT} --nccl-id-file runs/ssl/nccl.id)
EOF

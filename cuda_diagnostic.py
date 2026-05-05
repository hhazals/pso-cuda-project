#!/usr/bin/env python
# coding: utf-8
"""
CUDA / GPU Diagnostic for TensorFlow Multi-GPU Setup
Run: python cuda_diagnostic.py

Classifies the environment as one of:
  1  CUDA ready — TensorFlow multi-GPU OK
  2  GPUs visible in nvidia-smi but TF cannot initialise CUDA
  3  PyTorch sees devices but TF cannot (environment mismatch)
  4  No GPU visible at all
  5  Environment / library version mismatch likely
"""

import os
import sys
import subprocess
import platform
import time

SEP = "=" * 62

def _run(cmd, timeout=15):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except FileNotFoundError:
        return -1, "", f"{cmd[0]} not found"
    except Exception as e:
        return -1, "", str(e)


print(SEP)
print("  CUDA / GPU DIAGNOSTIC")
print(SEP)

# ── 1. Python & conda environment ──────────────────────────────
print("\n[1] PYTHON / CONDA ENVIRONMENT")
print(f"  Executable      : {sys.executable}")
print(f"  Python version  : {sys.version.split()[0]}")
print(f"  Platform        : {platform.platform()}")
print(f"  Conda env       : {os.environ.get('CONDA_DEFAULT_ENV', 'NOT SET')}")

# ── 2. Relevant environment variables ──────────────────────────
print("\n[2] RELEVANT ENV VARIABLES")
check_vars = [
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "CONDA_DEFAULT_ENV",
    "CUDA_HOME",
    "CUDA_PATH",
    "TF_CPP_MIN_LOG_LEVEL",
    "TF_FORCE_GPU_ALLOW_GROWTH",
]
for var in check_vars:
    val = os.environ.get(var, "NOT SET")
    display = val if len(val) <= 80 else val[:77] + "..."
    print(f"  {var:<30}: {display}")

# ── 3. CUDA tools (nvcc / nvidia-smi) ──────────────────────────
print("\n[3] SYSTEM CUDA TOOLS")
rc, out, err = _run(["nvcc", "--version"])
if rc == 0:
    for line in out.strip().split("\n"):
        print(f"  nvcc: {line}")
else:
    print(f"  nvcc: NOT FOUND or error — {err.strip()[:80]}")

print()
rc, out, err = _run(["nvidia-smi"])
nvidia_smi_ok = rc == 0
if nvidia_smi_ok:
    for line in out.strip().split("\n"):
        print(f"  {line}")
else:
    print(f"  nvidia-smi ERROR: {err.strip()[:200]}")
    print("  Check that the NVIDIA kernel driver is loaded.")

# GPU count from nvidia-smi
rc2, out2, _ = _run([
    "nvidia-smi",
    "--query-gpu=index,name,driver_version,memory.total",
    "--format=csv,noheader"
])
smi_gpu_count = 0
smi_gpu_names = []
if rc2 == 0 and out2.strip():
    for line in out2.strip().split("\n"):
        if line.strip():
            smi_gpu_count += 1
            smi_gpu_names.append(line.strip())

print(f"\n  GPUs found by nvidia-smi: {smi_gpu_count}")
for g in smi_gpu_names:
    print(f"    {g}")

# ── 4. TensorFlow GPU check ─────────────────────────────────────
print("\n[4] TENSORFLOW GPU CHECK")
tf_ok = False
tf_gpus = []
tf_version = "NOT INSTALLED"
tf_error = None

try:
    import tensorflow as tf
    tf_version = tf.__version__
    print(f"  TF version      : {tf_version}")

    # Enable memory growth so we don't hog all VRAM
    all_gpus = tf.config.list_physical_devices("GPU")
    for g in all_gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass

    tf_gpus = all_gpus
    print(f"  Visible GPUs    : {len(tf_gpus)}")
    for i, g in enumerate(tf_gpus):
        try:
            details = tf.config.experimental.get_device_details(g)
            dname = details.get("device_name", "unknown model")
        except Exception:
            dname = "unknown model"
        print(f"    GPU {i}: {g.name}  [{dname}]")

    if len(tf_gpus) == 0:
        print("  WARNING: TF sees 0 GPUs — CUDA initialisation failed.")
    else:
        print("\n  MATMUL SMOKE TEST (1024×1024 on each GPU):")
        for i, g in enumerate(tf_gpus):
            dev_name = g.name.replace("physical_device:", "")
            try:
                t0 = time.time()
                with tf.device(dev_name):
                    a = tf.random.normal([1024, 1024])
                    b = tf.random.normal([1024, 1024])
                    c = tf.matmul(a, b).numpy()
                elapsed = time.time() - t0
                print(f"    GPU {i}: OK  ({elapsed*1000:.0f} ms)")
                tf_ok = True
            except Exception as e:
                print(f"    GPU {i}: FAILED — {e}")

except ImportError:
    print("  TensorFlow is NOT installed in this environment.")
    tf_error = "ImportError"
except Exception as e:
    tf_error = str(e)
    print(f"  TF ERROR: {e}")
    import traceback
    traceback.print_exc()

# ── 5. PyTorch check (optional / diagnostic comparison) ─────────
print("\n[5] PYTORCH CHECK (diagnostic only, optional)")
torch_ok = False
torch_device_count = 0
try:
    import torch
    print(f"  PyTorch version    : {torch.__version__}")
    is_avail = torch.cuda.is_available()
    torch_device_count = torch.cuda.device_count()
    print(f"  CUDA available     : {is_avail}")
    print(f"  CUDA device count  : {torch_device_count}")
    if is_avail and torch_device_count > 0:
        for i in range(torch_device_count):
            print(f"    Device {i}: {torch.cuda.get_device_name(i)}")
        torch_ok = True
    elif torch_device_count > 0 and not is_avail:
        print("  NOTE: device_count > 0 but is_available=False")
        print("        This usually means a CUDA context initialisation error.")
        print("        Try: import torch; torch.cuda.init() to see the full error.")
except ImportError:
    print("  PyTorch not installed — skipping (not required for this project).")
except Exception as e:
    print(f"  PyTorch ERROR: {e}")

# ── 6. Library version fingerprint ──────────────────────────────
print("\n[6] KEY LIBRARY VERSIONS")
libs = ["tensorflow", "torch", "xgboost", "sklearn", "numpy", "pandas",
        "keras", "cupy"]
for lib in libs:
    try:
        mod = __import__(lib)
        ver = getattr(mod, "__version__", "?")
        print(f"  {lib:<16}: {ver}")
    except ImportError:
        print(f"  {lib:<16}: NOT installed")

# ── 7. DIAGNOSIS & CLASSIFICATION ───────────────────────────────
print("\n" + SEP)
print("  DIAGNOSIS")
print(SEP)

if tf_ok and len(tf_gpus) >= 3:
    status = 1
    headline = f"CUDA READY — TF sees {len(tf_gpus)}/3 GPUs, matmul passed"
elif tf_ok and len(tf_gpus) >= 1:
    status = 1
    headline = f"CUDA PARTIALLY READY — TF sees {len(tf_gpus)} GPU(s), matmul passed"
elif tf_version != "NOT INSTALLED" and len(tf_gpus) == 0 and smi_gpu_count > 0:
    status = 2
    headline = "nvidia-smi sees GPUs but TF cannot initialise CUDA"
elif tf_version != "NOT INSTALLED" and len(tf_gpus) == 0 and torch_ok:
    status = 3
    headline = "PyTorch sees CUDA devices but TF cannot — version mismatch"
elif tf_version == "NOT INSTALLED":
    status = 5
    headline = "TensorFlow not installed in this conda/venv environment"
elif smi_gpu_count == 0:
    status = 4
    headline = "No GPU detected — nvidia-smi found no devices"
else:
    status = 5
    headline = "Unknown state — check errors above"

print(f"\n  Status [{status}]: {headline}")
print()

# ── Actionable instructions per status ──────────────────────────
if status == 1:
    if len(tf_gpus) < 3:
        print("  NOTE: Only %d of the 3 expected RTX A4000 GPUs are visible." % len(tf_gpus))
        print("  Check CUDA_VISIBLE_DEVICES env var — it may be limiting visibility.")
        print("  Unset it with:  unset CUDA_VISIBLE_DEVICES")
        print()
    print("  Environment is ready. Suggested commands:")
    print()
    print("  # Run main script (background, full logging):")
    print("  cd ~/project")
    print("  mkdir -p outputs")
    print("  nohup python -u pso_patience100_v2.py \\")
    print("    > outputs/run_$(date +%F_%H%M%S).log 2>&1 &")
    print()
    print("  # With strict GPU check (stops if GPU not found):")
    print("  STRICT_GPU=1 nohup python -u pso_patience100_v2.py \\")
    print("    > outputs/run_$(date +%F_%H%M%S).log 2>&1 &")
    print()
    print("  # Monitor GPU utilisation:")
    print("  watch -n 2 nvidia-smi")
    print()
    print("  # Monitor log:")
    print("  tail -f outputs/run_*.log")

elif status == 2:
    print("  GPUs are physically present but TF cannot initialise CUDA.")
    print("  Most likely causes:")
    print("    a) TF version requires a different CUDA runtime version")
    print("    b) libcuda.so is not on LD_LIBRARY_PATH")
    print("    c) Another process holds exclusive GPU mode")
    print("    d) Driver was recently updated — reboot needed")
    print()
    print("  Diagnostic steps:")
    print("    # 1. Confirm driver is loaded:")
    print("    lsmod | grep nvidia")
    print()
    print("    # 2. Check CUDA library path:")
    print("    ls /usr/local/cuda/lib64/libcuda.so*")
    print("    ls /usr/lib/x86_64-linux-gnu/libcuda.so*")
    print()
    print("    # 3. Temporarily add to LD_LIBRARY_PATH and retry:")
    print("    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH")
    print("    python cuda_diagnostic.py")
    print()
    print("  TF/CUDA compatibility for RTX A4000 (Ampere, sm_86):")
    print("    TF 2.12  + CUDA 11.8 + cuDNN 8.6  (stable, recommended)")
    print("    TF 2.13  + CUDA 11.8 + cuDNN 8.6")
    print("    TF 2.15  + CUDA 12.2 + cuDNN 8.9")
    print()
    print("  Recommended conda environment creation:")
    print("    conda create -n tf_gpu python=3.10 -y")
    print("    conda activate tf_gpu")
    print("    conda install -c conda-forge cudatoolkit=11.8.0 cudnn=8.6.0 -y")
    print("    pip install tensorflow==2.12.0")
    print("    pip install scikit-learn xgboost matplotlib seaborn pandas numpy")
    print("    python cuda_diagnostic.py")

elif status == 3:
    print("  PyTorch sees CUDA but TF does not — library version conflict.")
    print()
    print("  Steps:")
    print("    conda create -n tf_gpu python=3.10 -y")
    print("    conda activate tf_gpu")
    print("    conda install -c conda-forge cudatoolkit=11.8.0 cudnn=8.6.0 -y")
    print("    pip install tensorflow==2.12.0")
    print("    pip install scikit-learn xgboost matplotlib seaborn pandas numpy")
    print("    # Install PyTorch in same env only if needed for diagnostics:")
    print("    pip install torch --index-url https://download.pytorch.org/whl/cu118")
    print("    python cuda_diagnostic.py")

elif status == 4:
    print("  No GPU found at all.")
    print()
    print("  Checklist:")
    print("    nvidia-smi                    # must show GPU table")
    print("    lsmod | grep nvidia           # kernel module must be loaded")
    print("    dmesg | grep -i nvidia        # driver load messages")
    print("    groups $USER                  # user should be in 'video' group")
    print("    sudo usermod -aG video $USER  # add to video group (relogin required)")

elif status == 5:
    print("  TensorFlow not installed or environment issue.")
    print()
    print("  Quick fix:")
    print("    conda activate <your_env>")
    print("    pip install tensorflow==2.12.0")
    print("    python cuda_diagnostic.py")

print()
print(SEP)
if status not in (1,):
    print("  *** STOP: do NOT run the 30×300 PSO until GPU is confirmed ready. ***")
    print("  *** A CPU-only run would take 10-50× longer and skew all benchmarks. ***")
    sys.exit(1)
else:
    print("  Diagnostic PASSED — GPU environment looks ready for PSO run.")
    sys.exit(0)

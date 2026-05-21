#!/usr/bin/env bash
# setup.sh — install the validated cu128 + bitsandbytes stack for mixed-arch QLoRA.
# Idempotent. Creates a fresh virtualenv at ~/blackwell-mixed-arch-venv.
# Run once on each machine that will train.
set -euo pipefail

VENV="${VENV:-$HOME/blackwell-mixed-arch-venv}"

echo "==> Target venv: $VENV"

# Ensure virtualenv binary is available (not python3-venv — that requires apt on Debian/Kali)
if ! command -v virtualenv >/dev/null 2>&1; then
    echo "==> Installing virtualenv (user-scope)"
    pip install --user --break-system-packages virtualenv || pip install --user virtualenv
    export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -x "$VENV/bin/python" ]; then
    echo "==> Creating venv"
    virtualenv "$VENV"
fi

PIP="$VENV/bin/pip"
PY="$VENV/bin/python"

echo "==> Upgrading pip"
$PIP install -U pip

echo "==> Installing PyTorch nightly cu128 (Blackwell sm_120 support)"
$PIP install --pre torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu128

echo "==> Installing transformers stack + bitsandbytes 0.49.2+"
$PIP install -r requirements.txt

echo "==> Sanity check: GPUs visible + bnb imports"
$PY - <<'PY'
import torch, sys
print(f"torch {torch.__version__} cuda_avail={torch.cuda.is_available()} n_gpus={torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu {i}: {p.name}  cc={p.major}.{p.minor}  vram={p.total_memory/1e9:.1f}G")
try:
    import bitsandbytes as bnb
    print(f"bnb {bnb.__version__} OK")
except Exception as e:
    print(f"bnb import FAILED: {e}", file=sys.stderr)
    sys.exit(1)
PY

echo ""
echo "==> Setup complete. To train:"
echo "    $PY examples/qlora_train.py --student Qwen/Qwen2.5-7B-Instruct ..."
echo "==> To run a load-only sanity check:"
echo "    $PY examples/load_test.py --student Qwen/Qwen2.5-7B-Instruct"

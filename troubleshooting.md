# Troubleshooting

Extended notes for failure modes the README only briefly mentions.

## "OOM at first forward pass" inside `chunk_gated_delta_rule` / sliding-window attention

**Symptom:**
```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 MiB. GPU 1 has a total
capacity of 11.94 GiB of which 0 bytes is free. ... If reserved but unallocated memory is
large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.
```

Inside the stack trace: `transformers/models/qwen3_5/modeling_qwen3_5.py:313 torch_chunk_gated_delta_rule`.

**Cause:** `device_map="auto"` placed almost all of one card's VRAM into model weights, leaving no room for activation buffers when the slow-path attention kernel runs.

**Fix order (cheapest first):**

1. Reduce `--max-seq-length` from 4096 → 2048 (halves attention activation memory; trivial)
2. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (already in our example scripts; handles fragmentation)
3. Tighten `max_memory` caps — leave 3 GiB per GPU instead of 2 GiB (`--headroom-gib 3`)
4. Install the fast-path libraries: `flash-linear-attention` + `causal-conv1d` (see next section)

## `pip install causal-conv1d` build fails with "g++ > 14.0"

**Symptom:**
```
RuntimeError: The current installed version of x86_64-linux-gnu-g++ (15.2.0) is greater
than the maximum required version by CUDA 12.4. Please make sure to use an adequate
version of x86_64-linux-gnu-g++ (>=6.0.0, <14.0).
```

**Cause:** `causal-conv1d` builds a CUDA extension via setuptools. Its pyproject.toml runs torch's CUDA compatibility check, which has a hard-coded "must be < g++ 14.0" rule for CUDA 12.4 even though g++ 15 works fine at the language level.

**Fix:** install `g++-13` (or `g++-12`) and rebuild with it explicitly:

```bash
# Debian/Ubuntu/Kali
sudo apt install g++-13
CC=gcc-13 CXX=g++-13 pip install causal-conv1d --no-build-isolation

# Verify
python -c "import causal_conv1d; print('OK')"
```

On RHEL/Fedora, use `gcc-toolset-12` or `devtoolset-13` and source-enable before pip.

## Silent CPU fallback / quantization not working on the 5070/5080/5090

**Symptom:** training runs, but `nvidia-smi` shows the Blackwell GPU at low utilization while CPU shows full saturation. Or bitsandbytes raises cryptic shape errors during model load.

**Cause:** Stock cu121 wheels do not have sm_120 SASS. The Blackwell card is detected but no kernel matches, so PyTorch falls back to CPU or fails inside bnb's 4-bit quantizer.

**Diagnosis:**
```bash
python -c "import torch; print(torch.version.cuda)"
```
If this prints `12.1`, you're on the wrong wheels.

**Fix:** reinstall from the cu128 nightly index per `setup.sh`.

```bash
pip install --pre --upgrade torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu128
```

## bitsandbytes 4-bit shape errors on Blackwell

**Symptom:** `RuntimeError: weight is on the meta device` or `Cannot copy out of meta Tensor` during 4-bit load.

**Cause:** bnb older than 0.49.2 does not have Blackwell 4-bit kernels. The quantizer can't dispatch and leaves weights on `meta` device.

**Fix:**
```bash
pip install -U "bitsandbytes>=0.49.2"
python -c "import bitsandbytes as bnb; print(bnb.__version__)"
```

## "Some modules are dispatched on the CPU or the disk" error during model load

**Symptom:**
```
ValueError: Some modules are dispatched on the CPU or the disk. Make sure you have enough
GPU RAM to fit the quantized model. If you want to dispatch the model on the CPU or the
disk while keeping these modules in 32-bit, you need to set
llm_int8_enable_fp32_cpu_offload=True and pass a custom device_map to from_pretrained.
```

**Cause:** `device_map="auto"` calculated that the model can't fit entirely on GPUs given your `max_memory` caps, and would need some on CPU — but the quantization config doesn't permit it.

**Fix:** add `llm_int8_enable_fp32_cpu_offload=True` to your `BitsAndBytesConfig`. Our example scripts already do this. If you wrote your own config, this is the missing line.

## WSL2 idle-shutdown killing detached training jobs

**Symptom:** you launch `nohup python qlora_train.py ... &` and disown, then come back hours later and the process is gone with no completion marker. WSL2 status shows the distro is stopped.

**Cause:** WSL2 (Windows 11) idle-shuts down the VM when it perceives no active sessions for a few minutes. Detached daemons inside the VM don't count as "activity" for this heuristic.

**Fix options:**

- Run training in a `tmux` or `screen` session (foreground, persistent). The session keeps stdin/stdout open which WSL counts as active.
- Add a `.wslconfig` entry on the Windows host to disable idle-shutdown:
  ```ini
  [wsl2]
  ; Time to wait before VM is shut down due to no activity. Set to -1 to disable.
  vmIdleTimeout=-1
  ```
- Have an external poller SSH in periodically to keep activity logged.

## Multi-card driver mismatch / one card invisible

**Symptom:** `nvidia-smi -L` shows all your cards, but `python -c "import torch; print(torch.cuda.device_count())"` reports fewer.

**Causes + fixes:**

- **Old NVIDIA driver** — Blackwell requires driver R560 or newer. Update via NVIDIA's installer (Windows) or the latest distro package (Linux).
- **`CUDA_VISIBLE_DEVICES` set** in the shell — check env vars; sometimes IDEs or shell rc files inject this.
- **WSL2 GPU passthrough config** — newer WSL versions sometimes drop newly-added cards until `wsl --shutdown` + relaunch. Try it.

## A GPU reports "GPU is lost" in nvidia-smi

**Symptom:**
```
Unable to determine the device handle for GPU1: 0000:41:00.0: GPU is lost. Reboot the
system to recover this GPU
```

**Cause:** WDDM driver hit a TDR fault that didn't recover. Often after long-running training jobs or with marginal PSU.

**Fix:** the error message is correct — a full system reboot is the only recovery. Partial reseating, sleep/wake, or `wsl --shutdown` will not clear the WDDM state. After reboot:

- Verify PSU has headroom for the card under load (multimeter the rail under stress)
- Check the PCIe slot/cable for marginal contact
- Consider lowering the GPU power limit via `nvidia-smi -pl <watts>` if the symptom recurs (e.g., 5090 → 525 W instead of 575 W)

## Forward pass extremely slow when model fits in VRAM

**Symptom:** 4-bit forward pass on a single token takes 10+ seconds despite seeming to fit in GPU memory.

**Cause:** subtle CPU offload via `llm_int8_enable_fp32_cpu_offload`. Even when most layers fit on GPU, a few might spill to CPU, and the layer-by-layer activation transfer over PCIe destroys throughput.

**Diagnosis:** check `model.hf_device_map` — if you see `'cpu'` in the values, that's why:

```python
devices_in_use = {str(v) for v in model.hf_device_map.values()}
print(devices_in_use)
# Want: {'0', '1', '2'} (or whatever GPU indices)
# Bad:  {'0', '1', '2', 'cpu'} — slow path
```

**Fix:** loosen `max_memory` caps (less headroom per GPU). If you can't, the model genuinely doesn't fit in your VRAM budget at full GPU placement — either add more GPU(s) or accept the CPU offload penalty.

## Mixed-arch run produces different numerical results on different cards

**Symptom:** running the same forward pass twice with different `CUDA_VISIBLE_DEVICES` orderings produces non-bit-identical logits.

**Cause:** SASS codegen for the same operation differs across SM levels. Floating-point reduction order varies between sm_86 / sm_89 / sm_120 fused multiply-add paths. Not a bug — a known consequence of mixed-arch in the same forward graph.

**Fix:** none needed for QLoRA training (LoRA adapter absorbs the noise — final converged weights are equivalent within standard training-noise tolerance). For inference where bit-exact reproducibility matters, pin to a single architecture for the inference path.

## `RuntimeError: FlashAttention only supports Ampere GPUs or newer`

**Symptom:** model load succeeds, but the first forward pass dies with the message above, and the stack ends inside `torch.nn.functional.scaled_dot_product_attention`.

**Cause:** PyTorch's SDPA dispatcher prefers FlashAttention 2, which has no kernels for pre-Ampere SM (Turing sm_75, Volta sm_70, etc.). If your mixed-arch pool includes a Turing card (TITAN RTX, T4, RTX 20-series) alongside newer hardware, FA2 dispatches and hard-errors.

**Fix:** disable FlashAttention SDPA before the first forward pass.

```python
import torch
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)
```

`qlora_train.py` does this automatically via `configure_sdp_backends()` when it detects any GPU with `prop.major < 8`. Performance impact is small for QLoRA training because gradient checkpointing dominates the activation budget anyway.

## `OutOfMemoryError` inside `cross_entropy` at `--max-seq-length 4096`

**Symptom:** training enters the first few steps, then OOMs on the smallest GPU while computing the loss. Trace ends in `torch.nn.functional.cross_entropy` or `loss.backward()`.

**Cause:** the loss tensor is shape `(batch × seq × vocab)`. Modern 30B-class models have vocabularies up to 250k tokens, so at `seq=4096` the materialized logits + loss buffer can spike 4-8 GiB on a single card — enough to evict the activation reserve on a 12 GiB GPU.

**Fix:** drop `--max-seq-length` to 2048 (the new default in `qlora_train.py`). Only push higher if your smallest GPU has 24 GiB+ headroom. Alternative: use a model with a smaller vocab (~32k-128k).

## Reporting issues

If you hit something not covered here, please open a GitHub issue with:

- Output of `python -c "import torch; print(torch.version.cuda, torch.__version__); print(torch.cuda.device_count()); import bitsandbytes as bnb; print(bnb.__version__)"`
- Output of `nvidia-smi -L`
- The full stack trace (not just the last line)
- Your model + `max_memory` configuration

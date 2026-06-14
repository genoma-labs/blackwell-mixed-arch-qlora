# Benchmarks

Measured numbers for the mixed-arch 4-bit recipe. Everything below is what was actually
observed on the reference rig — measured values are labeled **measured**, anything not directly
timed in the run is labeled **projected** and called out as such.

## Reference rig

| Slot | GPU | Arch | CC | VRAM |
|---|---|---|---|---|
| 0 | RTX 4070 SUPER | Ada | sm_89 | 12 GB |
| 1 | RTX 5070 | Blackwell | sm_120 | 12 GB |
| 2 | RTX 3090 | Ampere | sm_86 | 24 GB |
| | **Total** | | | **48 GB** |

**Software stack:** PyTorch `2.12.0.dev+cu128` (nightly), bitsandbytes `0.49.2`, transformers/accelerate/peft latest.
**Date:** 2026-05-20. No NVLink, no source builds. WDDM driver model (WSL2 + native Linux both exercised).

## Qwen3.6-27B, 4-bit NF4, `device_map="auto"`

Run with a deliberately **tight** per-card cap (~11 GiB/card) to force the multi-arch + CPU-offload
path and prove it degrades gracefully rather than OOMing.

| Metric | Result | Notes |
|---|---|---|
| Weight load (851 tensors) | **6:08** (368 s) — *measured* | bf16 → NF4 quantize on load |
| Weight placement | ~14 GB on GPU + ~6 GB CPU offload — *measured* | tight 11 GiB/card cap forces spill |
| `device_map` span | `['0', '1', 'cpu']` — *measured* | Ada + Blackwell + CPU all hosting layers |
| Forward pass | **22.81 s** for logits `(1, 9, 248320)` — *measured* | CPU-offload **slow path** (PCIe-bound) |
| Stability | zero NaN, zero driver crash, zero WSL VM cycle — *measured* | |

### Full-GPU layout (no CPU spill)

With the 3090's 24 GB in the pool and looser caps, the 27B weights fit entirely on-GPU (no CPU
offload). Per-token latency in that layout is **projected ~100–300 ms/token at seq 4096**
(comparable to a single 24 GB+ card) — *projected, not timed in this run*; the CPU-offload 22.81 s
above is the conservative floor caused by the tight cap, not the production number.

## ⚠️ Critical caveat: Blackwell holds weights, but cannot run the training/loss kernels

The validation above covers **weight load + forward logits**. A full *training* run (Qwen3.6-27B,
LoRA r=64, chunked-CE) exposed a hard limit:

> When a compute kernel dispatches onto the 5070 (sm_120) — specifically the `lm_head` matmul and
> the `cross_entropy` in the loss path — it errors:
> **`CUDA error: no kernel image is available for execution on the device`**.
> torch cu128 / bnb 0.49.2 ship no sm_120 **binary** for these ops (only PTX-JIT'able ops run).

**Implications:**
- Blackwell is usable as a **VRAM extender for weights + activations** in a mixed pool.
- The **trainable + loss path (`lm_head`, `cross_entropy`, optimizer step) must live on the
  Ampere/Ada cards.** Place `lm_head` on the largest non-Blackwell GPU.
- A **pure-Blackwell stack (e.g. 4× 5070) will not train this way** until torch ships sm_120
  binaries (or every op is PTX-JIT'd). Pair Blackwell with ≥1 Ampere/Ada card and pin the loss
  path there — or simply exclude Blackwell from the `device_map` for the SFT.

This does **not** affect inference (forward-only) or using Blackwell purely to hold weights.

## Reproduce

```bash
bash setup.sh
~/blackwell-mixed-arch-venv/bin/python examples/load_test.py --student Qwen/Qwen3.6-27B
# Tight-cap variant: add --headroom-gib 1 to force the CPU-offload path on small cards.
```

Contributions of numbers on other mixed-arch combos (2× 5070, 5090 + 3090, 5060 Ti stacks) are
welcome — see the repo README's Contributing section.

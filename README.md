# blackwell-mixed-arch-qlora

> **Validated recipe for 4-bit QLoRA training across mixed-architecture consumer NVIDIA GPUs** — Ampere (sm_86) + Ada (sm_89) + Blackwell (sm_120) in the same `device_map="auto"`, on PyTorch cu128 nightly + bitsandbytes 0.49.2. No source builds. No NVLink.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## TL;DR

Stock PyTorch wheels (cu121 and earlier) **do not ship `sm_120` kernels** for the RTX 50-series Blackwell architecture. This means a fresh `pip install torch` on a rig that contains a 5070/5080/5090 alongside older cards (3090, 4070, 4090, etc.) results in either silent CPU fallback or hard quantization failures inside bitsandbytes.

This repo documents the working recipe — what to install, how to configure `device_map="auto"` for asymmetric VRAM, the empirically-required `max_memory` budgeting, and the known caveats (Qwen3.5/3.6 `chunk_gated_delta_rule` OOM mitigation, `causal-conv1d` g++ version-check gotcha, etc.) — so that a multi-arch consumer rig can host 27B-class QLoRA training out of the box.

## Why this matters

RTX 50-series consumer Blackwell cards are **dramatically cheaper per GB of VRAM than the 5090 or any datacenter GPU**, and significantly more available. Stack 4× 5060 Ti 16 GB = 64 GB VRAM for less than the cost of a single 5090 (32 GB), with 4× redundancy (one card flakes → degraded run, not dead run).

| Config | Approx cost | VRAM | $/GB | TDP total | Single-point failure |
|---|---|---|---|---|---|
| **4× RTX 5060 Ti 16 GB** | **~$2,108** | **64 GB** | **$33** | 720 W | No |
| 4× RTX 5070 12 GB | ~$2,200 | 48 GB | $46 | 1000 W | No |
| 1× RTX 5090 32 GB | ~$2,200 | 32 GB | $69 | 575 W | Yes |
| 1× H100 80 GB | ~$25,000–30,000 | 80 GB | $375 | 700 W | Yes |

The 5060 Ti 16 GB stack is the most VRAM-per-dollar consumer config available. Lower TDP also means a single quality 850 W PSU can carry the whole rig without dual-PSU adapters.

The only thing blocking consumer-Blackwell-stacked training was the software stack — no documented multi-arch (sm_86 + sm_89 + sm_120) QLoRA recipe existed. **This repo closes that gap.**

## Quickstart

```bash
git clone https://github.com/genoma-labs/blackwell-mixed-arch-qlora
cd blackwell-mixed-arch-qlora
bash setup.sh
# Edit examples/qlora_train.py for your model + corpus, then:
~/blackwell-mixed-arch-venv/bin/python examples/qlora_train.py --student Qwen/Qwen2.5-7B-Instruct
```

## The recipe (validated stack)

| Package | Version | Why this version specifically |
|---|---|---|
| **PyTorch** | `2.12.0.dev` (nightly **cu128**) | Stock `cu121` wheels do not ship sm_120 kernels ([pytorch/pytorch#164342](https://github.com/pytorch/pytorch/issues/164342)). `cu128` nightlies do. |
| **bitsandbytes** | `0.49.2` or later | Adds Blackwell 4-bit kernel support. Older bnb silently fails on sm_120 weight quantization. |
| **transformers**, **accelerate**, **peft** | latest | `device_map="auto"` multi-arch routing; LoRA adapters |
| Python | 3.11 or 3.13 | Either works; cu128 wheels available for both |

The repo's `setup.sh` installs all of these in a fresh `virtualenv`. **Do NOT use cu121 wheels** if Blackwell is in your pool.

## Multi-arch device_map configuration

The critical bit is per-GPU `max_memory` caps that leave activation headroom on each card. Qwen3.5/3.6 use a `chunk_gated_delta_rule` attention kernel that is memory-hungry on the torch fallback path; cards filled close to capacity for weights leave no room for activations and OOM at the first forward pass.

```python
import torch
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
import os

# Critical for tight-fit multi-GPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True,  # safety net; not the primary path
)

# Auto-size: leave ~2 GiB per card for activation buffers
n_gpus = torch.cuda.device_count()
max_memory = {}
for i in range(n_gpus):
    vram_gb = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
    max_memory[i] = f"{int(vram_gb) - 2}GiB"
max_memory["cpu"] = "20GiB"  # rarely engaged if total GPU budget ≥ model weights

model = AutoModelForCausalLM.from_pretrained(
    "your/model-name",
    quantization_config=bnb,
    device_map="auto",
    max_memory=max_memory,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
```

The `int(vram_gb) - 2` cap is empirical: leaves enough margin without triggering CPU offload on the standard chunk_gated_delta_rule attention path.

## Validation

Reference rig (mixed-arch):
- Ada SM_89 (12 GB)
- Blackwell SM_120 (12 GB)
- Ampere SM_86 (24 GB)
- **Total: 48 GB**

Qwen3-class 27B 4-bit results:
- Weight load: **~6 minutes** for 851 weight tensors
- Forward pass: clean (logits shape correct, no NaN, no driver crash)
- Multi-arch coexist: confirmed — `hf_device_map` entries span `['0', '1', '2', 'cpu']` with layers on Ada, Blackwell, Ampere, and CPU offload all participating

See `benchmarks/` for full numbers across configurations.

## Known caveats (the things that bit us)

### 1. `chunk_gated_delta_rule` slow path is memory-hungry

Qwen3.5 / Qwen3.6 + transformers prints a warning:

```
The fast path is not available because one of the required library is not installed.
To install follow https://github.com/fla-org/flash-linear-attention#installation
and https://github.com/Dao-AILab/causal-conv1d
```

Without both libs installed, the torch fallback path keeps massive intermediate tensors and OOMs at the first forward pass on tight VRAM budgets. Fixes:

- Install `flash-linear-attention` (pure-Python, fast install)
- Install `causal-conv1d` (CUDA extension, **see caveat #2**)
- Or: reduce `--max-seq-length` to 2048 (halves attention activations) and rely on the `max_memory` caps shown above

### 2. `causal-conv1d` build fails on modern Linux distros

`pip install causal-conv1d` builds a CUDA extension. On Debian/Kali with `g++` 14+ (released 2024+):

```
RuntimeError: The current installed version of x86_64-linux-gnu-g++ (15.2.0)
is greater than the maximum required version by CUDA 12.4.
Please make sure to use an adequate version of g++ (>=6.0.0, <14.0).
```

Fix: install `g++-13`, then:

```bash
sudo apt install g++-13
CC=gcc-13 CXX=g++-13 pip install causal-conv1d
```

This is upstream's compatibility-table check, not a real incompatibility — `g++` 15 works fine at the language level, but the CUDA wheel checks the version string strictly.

### 3. Stock `cu121` wheels do not have Blackwell kernels

If you see silent CPU fallback when you expected GPU compute, or quantization failures inside bitsandbytes that don't surface a useful error — you are on the wrong CUDA wheel. Verify:

```bash
python -c "import torch; print(torch.version.cuda)"
# Should print 12.8 or later, NOT 12.1
```

If wrong, reinstall from the nightly cu128 index per `setup.sh`.

### 4. WSL2 idle-shutdown kills detached background jobs

If you train inside WSL2 on Windows, the WSL VM will idle-shutdown after a few minutes of perceived inactivity, killing any `nohup`/`setsid`-detached jobs that aren't actively producing console output. Workaround: run the training as a foreground command (use `tmux` or `screen` if you need persistence across SSH disconnects), not as a true background daemon.

### 5. Mixed-arch numerical non-determinism

SASS codegen differs across SM levels. FP32 rounding in attention reduction is not guaranteed bit-identical between layers on different architectures within the same forward pass. **This is fine for LoRA training** (the adapter absorbs the noise) but worth knowing if you ever need bit-reproducible inference.

## Power + thermal notes (for stacking)

Stacking 3-4 Blackwell GPUs in one chassis pushes total TDP into 800-1200 W territory. Practical notes:

- **Per-GPU power cables, not daisy-chains.** Each card on its own 8-pin/12VHPWR. Per-rail limits matter at 350W+ draw.
- **Multi-PSU is OK** with an Add2PSU adapter to sync power-on. Common for 3-4 card builds.
- **Front-to-back airflow + multiple case fans** at minimum. Open-bench frames are the no-thought solution for 4-card builds.

## Repo structure

```
.
├── README.md              # this file
├── LICENSE                # Apache 2.0
├── setup.sh               # install script (cu128 + bnb + transformers stack)
├── requirements.txt       # pinned deps
├── examples/
│   ├── load_test.py       # multi-arch 4-bit load + forward-pass sanity check
│   └── qlora_train.py     # minimal QLoRA trainer (parameterized for any HF model)
├── troubleshooting.md     # extended caveat coverage
└── benchmarks/            # measured numbers across hardware combos
```

## Contributing

Issues and PRs welcome — especially if you have working configurations on different mixed-arch combos (e.g., 5070 + 4070 Ti Super, or 2× 5070 stacked, or 5090 + 3090). The more configurations validated, the stronger the recipe.

## References

- [PyTorch Blackwell (sm_120) support tracking issue #164342](https://github.com/pytorch/pytorch/issues/164342)
- [bitsandbytes installation docs](https://huggingface.co/docs/bitsandbytes/main/en/installation)
- [bnb 4-bit NF4 on Blackwell issue #1851](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1851)
- [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)
- [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d)
- [NVIDIA Unsloth Blackwell training](https://developer.nvidia.com/blog/train-an-llm-on-an-nvidia-blackwell-desktop-with-unsloth-and-scale-it/)

## License

Apache 2.0 — see [LICENSE](LICENSE).

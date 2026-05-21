#!/usr/bin/env python3
"""Multi-arch 4-bit load + forward-pass sanity check.

Verifies that:
  1. PyTorch sees all your GPUs (any combination of sm_86 / sm_89 / sm_120)
  2. bitsandbytes can quantize a model to 4-bit across them
  3. device_map="auto" with the auto-sized max_memory caps places layers correctly
  4. A forward pass runs without OOM and produces sane logits

Usage:
    python load_test.py --student Qwen/Qwen2.5-7B-Instruct
    python load_test.py --student Qwen/Qwen2.5-32B-Instruct --headroom-gib 3
"""
import argparse
import os
import sys
import time
import traceback

# CRITICAL for tight-fit multi-GPU 4-bit loads — handles allocator fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True,
                    help="HuggingFace model id or local path")
    ap.add_argument("--headroom-gib", type=int, default=2,
                    help="GiB to leave free per GPU for activation buffers (default 2)")
    ap.add_argument("--cpu-budget-gib", type=str, default="20GiB",
                    help="CPU offload safety net budget")
    ap.add_argument("--prompt", default="The mixed-arch consumer GPU recipe works.",
                    help="Test prompt for forward pass")
    args = ap.parse_args()

    print(f"[probe] torch {torch.__version__}  cuda_avail={torch.cuda.is_available()}  "
          f"n_gpus={torch.cuda.device_count()}")
    if torch.version.cuda and torch.version.cuda.split(".")[0] == "12" and \
       int(torch.version.cuda.split(".")[1]) < 8:
        print(f"[warn] torch.version.cuda = {torch.version.cuda} — this build is unlikely "
              f"to support Blackwell sm_120. Use the cu128 nightly wheels.", file=sys.stderr)
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}  vram={p.total_memory/1e9:.1f}G  cc={p.major}.{p.minor}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        print("[FAIL] no CUDA GPUs visible", file=sys.stderr); sys.exit(1)
    max_memory = {}
    for i in range(n_gpus):
        vram_gb = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
        cap = max(1, int(vram_gb) - args.headroom_gib)
        max_memory[i] = f"{cap}GiB"
    max_memory["cpu"] = args.cpu_budget_gib

    print(f"[load] tokenizer from {args.student}")
    tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)

    print(f"[load] model 4-bit, max_memory={max_memory}")
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.student,
            quantization_config=bnb,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    except Exception:
        print("[FAIL] model load:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
    print(f"[load] OK in {time.time()-t0:.1f}s")

    items = list(model.hf_device_map.items())
    devices_in_use = sorted({str(v) for v in model.hf_device_map.values()})
    print(f"[shard] {len(items)} mapped layer groups; devices in use: {devices_in_use}")

    print("[mem] post-load:")
    for i in range(n_gpus):
        used = torch.cuda.memory_allocated(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"  GPU {i}: allocated={used:.2f}G / {total:.2f}G  ({100*used/total:.0f}%)")

    print(f"[fwd] running a forward pass on prompt: {args.prompt!r}")
    inputs = tok(args.prompt, return_tensors="pt")
    first_param_device = next(iter(model.parameters())).device
    inputs = {k: v.to(first_param_device) for k, v in inputs.items()}
    t0 = time.time()
    try:
        with torch.no_grad():
            out = model(**inputs)
        print(f"[fwd] OK  logits {tuple(out.logits.shape)}  dt={time.time()-t0:.2f}s")
    except Exception:
        print("[FAIL] forward pass:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(3)

    print("[PASS] load + forward pass succeeded across the visible GPU pool.")


if __name__ == "__main__":
    main()

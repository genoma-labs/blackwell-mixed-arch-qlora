#!/usr/bin/env python3
"""Minimal QLoRA trainer for mixed-arch consumer GPU pools.

Demonstrates the validated configuration:
  - bnb 4-bit (nf4 + double quant) on multi-arch Blackwell + Ampere + Ada
  - device_map="auto" with auto-sized per-GPU max_memory caps
  - CPU offload as safety net (not primary path) via llm_int8_enable_fp32_cpu_offload
  - PYTORCH_CUDA_ALLOC_CONF=expandable_segments handles fragmentation
  - gradient_checkpointing for memory-efficient backward
  - LoRA adapters on q_proj/k_proj/v_proj/o_proj (Qwen3-class)

Usage:
    python qlora_train.py \\
        --student Qwen/Qwen2.5-7B-Instruct \\
        --dataset HuggingFaceH4/ultrachat_200k \\
        --out-dir runs/my_qlora \\
        --num-epochs 1 --lora-r 64

Bring-your-own:
    --student      Any HF causal LM that fits across your GPU pool at 4-bit
    --dataset      Any chat-format HF dataset, OR a local jsonl with "prompt"/"response" keys
    Adjust --target-modules per model architecture if not Qwen-class.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments,
)


def auto_max_memory(headroom_gib: int = 2, cpu_budget: str = "20GiB"):
    """Per-GPU caps that leave activation headroom; CPU safety net."""
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No CUDA GPUs visible")
    mm = {}
    for i in range(n_gpus):
        vram_gb = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
        cap = max(1, int(vram_gb) - headroom_gib)
        mm[i] = f"{cap}GiB"
    mm["cpu"] = cpu_budget
    return mm


def configure_sdp_backends():
    """If any visible GPU is pre-Ampere (sm < 80), disable FlashAttention SDPA.

    FA2 hard-errors on Turing (TITAN RTX, T4, etc.); PyTorch otherwise picks it
    by default. We fall back to math + mem-efficient SDPA so mixed-arch pools
    with one Turing card don't crash at first forward pass.
    """
    pre_ampere = False
    for i in range(torch.cuda.device_count()):
        if torch.cuda.get_device_properties(i).major < 8:
            pre_ampere = True
            break
    if pre_ampere:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        print("[train] pre-Ampere GPU detected — FlashAttention SDPA disabled")


def warn_if_big_card_not_last():
    """On a heterogeneous pool, the lm_head (and its cross-entropy loss spike)
    lands on the last-filled GPU. If the largest-VRAM card isn't last, that spike
    hits a smaller card and can OOM — see troubleshooting.md. We can't reorder
    devices here (CUDA is already initialized), so we just advise the env var.
    """
    n = torch.cuda.device_count()
    if n < 2:
        return
    vram = [torch.cuda.get_device_properties(i).total_memory for i in range(n)]
    biggest = max(range(n), key=lambda i: vram[i])
    if biggest != n - 1 and max(vram) - min(vram) > 2 * (1024 ** 3):
        order = [i for i in range(n) if i != biggest] + [biggest]
        print(f"[train] WARN: largest GPU is index {biggest}, not last. The lm_head "
              f"loss spike will land on GPU {n - 1}. For tight fits, relaunch with "
              f"CUDA_VISIBLE_DEVICES={','.join(map(str, order))} so the big card is last.")


def load_local_jsonl(path: Path) -> Dataset:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "prompt" in r and "response" in r:
                rows.append({"prompt": r["prompt"], "response": r["response"]})
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="HF model id or local path")
    ap.add_argument("--dataset", required=True,
                    help="HF dataset id (chat format) OR local jsonl with prompt/response keys")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj",
                    help="Comma-separated module names for LoRA injection")
    ap.add_argument("--max-seq-length", type=int, default=2048,
                    help="Tokens per training sequence. Default 2048 is safe across "
                         "12 GiB cards for ~30B-class models (vocab up to ~250k). "
                         "Push higher only if your smallest card is 24 GiB+.")
    ap.add_argument("--per-device-batch-size", type=int, default=1)
    ap.add_argument("--gradient-accumulation", type=int, default=16)
    ap.add_argument("--headroom-gib", type=int, default=2,
                    help="GiB free per GPU for activation buffers (default 2)")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    print(f"[train] student: {args.student}")
    print(f"[train] dataset: {args.dataset}")
    print(f"[train] LoRA r={args.lora_r} alpha={args.lora_alpha} drop={args.lora_dropout}")
    print(f"[train] lr={args.lr} epochs={args.num_epochs} max_seq={args.max_seq_length}")

    # ---- load + tokenize dataset
    ds_path = Path(args.dataset)
    if ds_path.exists():
        ds = load_local_jsonl(ds_path)
    else:
        # Pull from HF; expect a 'messages' or 'prompt'/'response' column
        d = load_dataset(args.dataset, split="train_sft" if "ultrachat" in args.dataset else "train")
        ds = d
    print(f"[train] dataset size: {len(ds)}")

    tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tokenize(example):
        # Try chat template first (cleaner), fall back to prompt+response concat
        msgs = example.get("messages")
        if msgs is None:
            msgs = [
                {"role": "user", "content": example.get("prompt", "")},
                {"role": "assistant", "content": example.get("response", "")},
            ]
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok(full, truncation=True, max_length=args.max_seq_length,
                  add_special_tokens=False)["input_ids"]
        return {"input_ids": ids, "labels": ids[:], "attention_mask": [1] * len(ids)}

    ds = ds.map(tokenize, remove_columns=ds.column_names, num_proc=4)
    ds = ds.shuffle(seed=42)

    # ---- load 4-bit model with auto-sized per-GPU caps
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    configure_sdp_backends()
    warn_if_big_card_not_last()
    mm = auto_max_memory(headroom_gib=args.headroom_gib)
    print(f"[train] loading student 4-bit, max_memory={mm}")
    model = AutoModelForCausalLM.from_pretrained(
        args.student,
        quantization_config=bnb,
        device_map="auto",
        max_memory=mm,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # ---- LoRA
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules.split(","),
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---- training
    targs = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_steps=200,
        save_total_limit=3,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        report_to="none",
        remove_unused_columns=False,
    )
    collator = DataCollatorForLanguageModeling(tok, mlm=False)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(str(out / "final_adapter"))
    print(f"[done] LoRA adapter saved to {out / 'final_adapter'}")


if __name__ == "__main__":
    main()

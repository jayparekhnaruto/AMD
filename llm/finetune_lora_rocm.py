"""
llm/finetune_lora_rocm.py  (component 5 — fine-tune the local LLM on NOC data)
-------------------------------------------------------------------
LoRA/PEFT supervised fine-tuning of a local instruct model on the NOC SFT data,
optimized for an AMD MI300X (ROCm). Run inside AMD's PyTorch-ROCm container:

  docker run -it --device=/dev/kfd --device=/dev/dri --group-add video \
      -v $PWD:/work rocm/pytorch:latest

  pip install "transformers>=4.44" peft trl datasets accelerate bitsandbytes
  python llm/finetune_lora_rocm.py \
      --base meta-llama/Llama-3.1-8B-Instruct \
      --train data/noc_sft_train.jsonl --val data/noc_sft_val.jsonl \
      --out llm/adapters/noc-lora

Notes for MI300X:
  * gfx942; set PYTORCH_ROCM_ARCH=gfx942 in the environment.
  * 192 GB HBM3 means an 8B base trains in bf16 with full LoRA and no quantization
    needed; for 70B use QLoRA (load_in_4bit) which still fits with headroom.
  * Flash-attention via the ROCm build (attn_implementation="flash_attention_2"
    when the ROCm wheel supports it; otherwise "sdpa").
"""
from __future__ import annotations
import argparse
import os

os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx942")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--train", default="data/noc_sft_train.jsonl")
    ap.add_argument("--val", default="data/noc_sft_val.jsonl")
    ap.add_argument("--out", default="llm/adapters/noc-lora")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bsz", type=int, default=4)
    ap.add_argument("--qlora", action="store_true", help="4-bit base (use for 70B)")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant = None
    if args.qlora:
        quant = BitsAndBytesConfig(load_in_4bit=True,
                                   bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16,
        quantization_config=quant, attn_implementation="sdpa")

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])

    ds = load_dataset("json", data_files={"train": args.train, "val": args.val})

    def fmt(ex):
        return {"text": tok.apply_chat_template(ex["messages"], tokenize=False,
                                                add_generation_prompt=False)}
    ds = ds.map(fmt, remove_columns=ds["train"].column_names)

    cfg = SFTConfig(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bsz, gradient_accumulation_steps=2,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05,
        logging_steps=10, eval_strategy="epoch", save_strategy="epoch",
        bf16=True, max_seq_length=1024, packing=True,
        report_to="none", dataset_text_field="text")

    trainer = SFTTrainer(model=model, processing_class=tok, peft_config=lora,
                         args=cfg, train_dataset=ds["train"],
                         eval_dataset=ds["val"])
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"LoRA adapter saved -> {args.out}")
    print(f"Serve it:  ADAPTER={args.out} bash llm/serve_vllm_rocm.sh")


if __name__ == "__main__":
    main()

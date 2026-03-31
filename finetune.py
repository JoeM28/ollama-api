"""
Fine-tune Qwen3 for Customer ID Audit using QLoRA (Unsloth)
============================================================
Hardware requirements:
  - Local (this machine):  RTX 4050 6GB  ->  use MODEL = "unsloth/Qwen3-4B"
  - Google Colab free T4:  15 GB VRAM   ->  use MODEL = "unsloth/Qwen3-8B"

Setup (run once):
  pip install unsloth
  pip install --upgrade trl transformers accelerate peft datasets

Usage:
  python finetune.py                         # trains and exports to GGUF
  python finetune.py --model unsloth/Qwen3-8B --epochs 5
"""

import argparse
import os

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model",        default="unsloth/Qwen3-4B",    help="Base model from HuggingFace")
parser.add_argument("--data",         default="training_data.jsonl",  help="Training data JSONL")
parser.add_argument("--output-dir",   default="./qwen3-cid-audit",    help="Where to save LoRA adapters")
parser.add_argument("--gguf-dir",     default="./gguf_export",        help="Where to save GGUF for Ollama")
parser.add_argument("--epochs",       type=int,   default=3)
parser.add_argument("--batch-size",   type=int,   default=1)
parser.add_argument("--grad-accum",   type=int,   default=8)
parser.add_argument("--lora-rank",    type=int,   default=8,          help="LoRA rank (lower = less VRAM)")
parser.add_argument("--max-seq-len",  type=int,   default=2048)
parser.add_argument("--quant",        default="q4_k_m",               help="GGUF quantization level")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Load model with Unsloth (4-bit QLoRA)
# ---------------------------------------------------------------------------
from unsloth import FastLanguageModel
import torch

print(f"\nLoading model : {args.model}")
print(f"Max seq len   : {args.max_seq_len}")
print(f"LoRA rank     : {args.lora_rank}\n")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = args.model,
    max_seq_length = args.max_seq_len,
    load_in_4bit   = True,       # QLoRA — essential for 6GB VRAM
    dtype          = None,       # auto-detect (bfloat16 if supported, else float16)
)

# Add LoRA adapters
model = FastLanguageModel.get_peft_model(
    model,
    r                   = args.lora_rank,
    lora_alpha          = args.lora_rank * 2,
    lora_dropout        = 0.05,
    target_modules      = ["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
    bias                = "none",
    use_gradient_checkpointing = "unsloth",  # saves ~30% VRAM
)

# ---------------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------------
from datasets import Dataset
import json

print(f"Loading training data: {args.data}")

with open(args.data) as f:
    raw = [json.loads(line) for line in f if line.strip()]

print(f"Examples loaded: {len(raw)}\n")

# Apply chat template to each example
def apply_template(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}

dataset = Dataset.from_list(raw).map(apply_template)

# 90/10 train/eval split
split   = dataset.train_test_split(test_size=0.1, seed=42)
train_ds = split["train"]
eval_ds  = split["test"]

print(f"Train examples : {len(train_ds)}")
print(f"Eval examples  : {len(eval_ds)}\n")

# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model           = model,
    tokenizer       = tokenizer,
    train_dataset   = train_ds,
    eval_dataset    = eval_ds,
    dataset_text_field = "text",
    max_seq_length  = args.max_seq_len,
    dataset_num_proc = 2,
    args = TrainingArguments(
        output_dir               = args.output_dir,
        num_train_epochs         = args.epochs,
        per_device_train_batch_size  = args.batch_size,
        per_device_eval_batch_size   = args.batch_size,
        gradient_accumulation_steps  = args.grad_accum,
        warmup_ratio             = 0.05,
        learning_rate            = 2e-4,
        fp16                     = not torch.cuda.is_bf16_supported(),
        bf16                     = torch.cuda.is_bf16_supported(),
        logging_steps            = 10,
        eval_strategy            = "epoch",
        save_strategy            = "epoch",
        save_total_limit         = 2,
        load_best_model_at_end   = True,
        optim                    = "adamw_8bit",   # 8-bit Adam saves VRAM
        seed                     = 42,
        report_to                = "none",          # set to "wandb" if you want tracking
    ),
)

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
print("Starting training...\n")
trainer_stats = trainer.train()

print(f"\nTraining complete.")
print(f"  Runtime    : {trainer_stats.metrics.get('train_runtime', 0):.0f}s")
print(f"  Train loss : {trainer_stats.metrics.get('train_loss', 0):.4f}")

# ---------------------------------------------------------------------------
# Save LoRA adapters
# ---------------------------------------------------------------------------
os.makedirs(args.output_dir, exist_ok=True)
model.save_pretrained(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
print(f"\nLoRA adapters saved to: {args.output_dir}")

# ---------------------------------------------------------------------------
# Export to GGUF (for Ollama)
# ---------------------------------------------------------------------------
os.makedirs(args.gguf_dir, exist_ok=True)
print(f"\nExporting to GGUF ({args.quant}) -> {args.gguf_dir} ...")

model.save_pretrained_gguf(
    args.gguf_dir,
    tokenizer,
    quantization_method = args.quant,
)

# List exported files
gguf_files = [f for f in os.listdir(args.gguf_dir) if f.endswith(".gguf")]
print(f"GGUF files: {gguf_files}")

# ---------------------------------------------------------------------------
# Write Ollama Modelfile
# ---------------------------------------------------------------------------
if gguf_files:
    gguf_path = os.path.join(args.gguf_dir, gguf_files[0])
    modelfile_path = os.path.join(args.gguf_dir, "Modelfile")
    modelfile_content = f"""FROM {gguf_path}

SYSTEM \"\"\"You are an expert in customer identity management and entity resolution systems.

You will be given an account history JSON containing a sequence of records for a single account. Each record has demographics (firstName, lastName, address, email, phone, nationalId, dateOfBirth), a customerId, and a changeDetail block that tells you what fields changed and what the clustering engine decided.

Your job is to analyze the history and produce a structured assessment of the Customer ID change.

RULES:
- A Customer ID change is JUSTIFIED when a high-identity field changes: lastName, nationalId, dateOfBirth
- A Customer ID change is NOT JUSTIFIED when only low-identity fields change: email, phone, address
- firstName changes are ambiguous and require NEEDS_REVIEW

Always respond in the exact structured format you were trained on.\"\"\"

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_predict 1024
"""
    with open(modelfile_path, "w") as f:
        f.write(modelfile_content)

    print(f"\nModelfile written to: {modelfile_path}")
    print("\n" + "="*60)
    print("NEXT STEPS — load into Ollama:")
    print("="*60)
    print(f"  ollama create qwen3-cid-audit -f {modelfile_path}")
    print(f"  ollama run qwen3-cid-audit")
    print(f"\nThen update batch_analyze.py:")
    print(f"  --model qwen3-cid-audit")
    print("="*60)

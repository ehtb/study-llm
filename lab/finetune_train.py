"""
LoRA fine-tuning of a pretrained chat model: SFT, then DPO.

The notebook loop from notebooks/beyond/2_finetuning.ipynb packaged as a
script. Loads TinyLlama-1.1B-Chat, wraps it in a LoRA adapter, trains that
adapter on medical Q&A pairs (Supervised Fine-Tuning), then continues training
it on preference pairs (Direct Preference Optimization) so the model learns
to prefer better responses, not just imitate good ones.

Both stages only ever update the LoRA adapter (~0.2% of parameters). The base
model's weights are frozen and reused as the DPO reference policy, so no
second full model copy is needed.

Usage
-----
    python finetune_train.py                              # fresh run: SFT then DPO
    python finetune_train.py --skip-dpo                    # SFT only
    python finetune_train.py --resume a3f1c2b4              # reuse a saved SFT adapter, run DPO
    python finetune_train.py --resume a3f1c2b4 --skip-dpo   # re-run SFT eval only, no training
    python finetune_train.py --sft-subset-size 1000 --dpo-subset-size 400
    python finetune_train.py --device cuda
    python finetune_train.py --device cuda --checkpoint-dir /workspace/checkpoints

On CUDA, the base model loads in bf16 automatically (fp32 elsewhere, where lower
precision risks NaNs). Adapters are saved to <checkpoint-dir>/finetune_train_<id>/
(gitignored by default under lab/checkpoints/).
"""

import os
import gc
import uuid
import argparse

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel, get_peft_model, TaskType
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer, DPOConfig, DPOTrainer

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="LoRA fine-tune TinyLlama with SFT, then DPO",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--resume", metavar="ID",
                    help="reuse the SFT adapter saved by this run ID instead of training one")
parser.add_argument("--model-name", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    help="base chat model to adapt")
parser.add_argument("--skip-sft", action="store_true", help="skip the SFT stage (requires --resume)")
parser.add_argument("--skip-dpo", action="store_true", help="skip the DPO stage")
parser.add_argument("--sft-subset-size", type=int, default=500,
                    help="medical flashcard examples to train SFT on")
parser.add_argument("--dpo-subset-size", type=int, default=200,
                    help="preference pairs to train DPO on")
parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank (lower = fewer trainable params)")
parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA scaling factor (effective scale = alpha/r)")
parser.add_argument("--sft-lr", type=float, default=2e-4, help="SFT learning rate")
parser.add_argument("--dpo-lr", type=float, default=5e-5, help="DPO learning rate (lower — more delicate)")
parser.add_argument("--dpo-beta", type=float, default=0.1, help="DPO KL penalty against the reference policy")
parser.add_argument("--max-length", type=int, default=256, help="max sequence length in tokens")
parser.add_argument("--batch-size", type=int, default=1, help="per-device batch size")
parser.add_argument("--grad-accum", type=int, default=8, help="gradient accumulation steps")
parser.add_argument("--device", default="auto", help="cpu | cuda | mps | auto")
parser.add_argument("--checkpoint-dir", default="checkpoints",
                    help="directory to save/load adapters (point this at a mounted "
                         "volume, e.g. /workspace/checkpoints, to persist across pod restarts)")
cli = parser.parse_args()

if cli.skip_sft and not cli.resume:
    parser.error("--skip-sft requires --resume <ID> so there's an adapter to load")

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

if cli.device == "auto":
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
else:
    device = cli.device

# fp16/bf16 can produce NaNs on MPS; fp32 is the safe default there. On CUDA
# (e.g. a RunPod GPU pod), bf16 halves memory and roughly doubles throughput
# with no stability cost, so use it whenever the GPU supports it.
if device == "cuda" and torch.cuda.is_bf16_supported():
    dtype = torch.bfloat16
else:
    dtype = torch.float32
use_bf16 = dtype is torch.bfloat16

# ---------------------------------------------------------------------------
# Run ID and adapter paths
# ---------------------------------------------------------------------------

run_id = cli.resume or uuid.uuid4().hex[:8]
RUN_DIR = f"{cli.checkpoint_dir}/finetune_train_{run_id}"
SFT_ADAPTER = f"{RUN_DIR}/sft-adapter"
DPO_ADAPTER = f"{RUN_DIR}/dpo-adapter"
os.makedirs(RUN_DIR, exist_ok=True)

if cli.resume and not os.path.exists(SFT_ADAPTER):
    parser.error(f"--resume {cli.resume} but no SFT adapter found at {SFT_ADAPTER}")

# ---------------------------------------------------------------------------
# Generation helper — used to inspect the model at each stage
# ---------------------------------------------------------------------------

medical_prompts = [
    "What are the common symptoms of pneumonia?",
    "What is the difference between type 1 and type 2 diabetes?",
    "What is the relationship between very low Mg2+ levels, PTH levels, and Ca2+ levels?",
]


def generate(model, tokenizer, prompt, max_new_tokens=100):
    was_training = model.training
    model.eval()

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    if was_training:
        model.train()
    return response.strip()


def show_answers(label, model, tokenizer):
    print(f"\n--- {label} ---")
    for p in medical_prompts:
        print(f"\nQ: {p}")
        print(f"A: {generate(model, tokenizer, p)}")

# ---------------------------------------------------------------------------
# Load base model and tokenizer
# ---------------------------------------------------------------------------

print(f"\nRun ID      : {run_id}")
print(f"Device      : {device}")
print(f"Base model  : {cli.model_name}\n")

tokenizer = AutoTokenizer.from_pretrained(cli.model_name)

def load_base_model():
    m = AutoModelForCausalLM.from_pretrained(cli.model_name, torch_dtype=dtype).to(device)
    tokenizer.pad_token = tokenizer.eos_token
    m.config.pad_token_id = tokenizer.pad_token_id
    m.generation_config.pad_token_id = tokenizer.pad_token_id
    m.generation_config.max_length = None
    return m

base_model = load_base_model()
total_params = sum(p.numel() for p in base_model.parameters())
bytes_per_param = 2 if use_bf16 else 4
print(f"Parameters  : {total_params:,}  (~{total_params * bytes_per_param / 1e9:.1f} GB {'bf16' if use_bf16 else 'fp32'})")

# ---------------------------------------------------------------------------
# Stage 1: SFT — teach the format of helpful answers through imitation
# ---------------------------------------------------------------------------

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=cli.lora_r,
    lora_alpha=cli.lora_alpha,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

if cli.skip_sft:
    print(f"\nSkipping SFT — loading adapter from {SFT_ADAPTER}")
    sft_model = PeftModel.from_pretrained(base_model, SFT_ADAPTER, is_trainable=True)
else:
    sft_model = get_peft_model(base_model, lora_config)
    print()
    sft_model.print_trainable_parameters()

    show_answers("Base model (before finetuning)", base_model, tokenizer)

    dataset = load_dataset("medalpaca/medical_meadow_medical_flashcards", split="train")
    dataset = dataset.select(range(cli.sft_subset_size))

    def format_medical(example):
        return {"messages": [
            {"role": "user", "content": example["input"]},
            {"role": "assistant", "content": example["output"]},
        ]}

    dataset = dataset.map(format_medical, remove_columns=dataset.column_names)
    print(f"\nSFT examples: {len(dataset)}")

    sft_config = SFTConfig(
        output_dir=f"{RUN_DIR}/sft-output",
        num_train_epochs=1,
        per_device_train_batch_size=cli.batch_size,
        gradient_accumulation_steps=cli.grad_accum,
        learning_rate=cli.sft_lr,
        max_length=cli.max_length,
        logging_steps=10,
        save_strategy="no",
        fp16=False, bf16=use_bf16,
        gradient_checkpointing=True,
        dataloader_pin_memory=False,
        report_to="none",
    )
    sft_trainer = SFTTrainer(model=sft_model, args=sft_config, train_dataset=dataset, processing_class=tokenizer)

    print(f"Training {sft_config.num_train_epochs} epoch(s), "
          f"{len(sft_trainer.get_train_dataloader())} steps\n")
    sft_trainer.train()

    sft_model.save_pretrained(SFT_ADAPTER)
    print(f"\nSFT adapter saved to {SFT_ADAPTER}/")
    show_answers("After SFT", sft_model, tokenizer)

# ---------------------------------------------------------------------------
# Stage 2: DPO — learn to prefer the better of two responses
# ---------------------------------------------------------------------------

if cli.skip_dpo:
    print("\n--skip-dpo set; stopping after SFT.")
    print(f"To run DPO on this adapter: python finetune_train.py --resume {run_id}")
else:
    # Free the SFT model and reload a clean base model — DPO reloads the SFT
    # adapter as its trainable starting point, so nothing here needs gradients.
    del sft_model, base_model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    dpo_base = load_base_model()
    dpo_model = PeftModel.from_pretrained(dpo_base, SFT_ADAPTER, is_trainable=True)
    print("\nLoaded SFT adapter — DPO will refine these weights")
    dpo_model.print_trainable_parameters()

    dpo_dataset = load_dataset("argilla/distilabel-intel-orca-dpo-pairs", split="train")
    dpo_dataset = dpo_dataset.filter(lambda x: x["status"] != "tie")
    dpo_dataset = dpo_dataset.select(range(min(cli.dpo_subset_size, len(dpo_dataset))))

    def format_dpo(example):
        return {
            "prompt": [{"role": "user", "content": example["input"]}],
            "chosen": [{"role": "assistant", "content": example["chosen"]}],
            "rejected": [{"role": "assistant", "content": example["rejected"]}],
        }

    dpo_dataset = dpo_dataset.map(format_dpo, remove_columns=dpo_dataset.column_names)
    print(f"\nDPO examples: {len(dpo_dataset)}")

    dpo_config = DPOConfig(
        output_dir=f"{RUN_DIR}/dpo-output",
        num_train_epochs=1,
        per_device_train_batch_size=cli.batch_size,
        gradient_accumulation_steps=cli.grad_accum,
        learning_rate=cli.dpo_lr,
        max_length=cli.max_length,
        beta=cli.dpo_beta,
        logging_steps=5,
        save_strategy="no",
        fp16=False, bf16=use_bf16,
        gradient_checkpointing=True,
        dataloader_pin_memory=False,
        report_to="none",
        remove_unused_columns=False,
    )
    # ref_model=None: with LoRA, the frozen base weights double as the
    # reference policy, so no second full model copy is needed.
    dpo_trainer = DPOTrainer(model=dpo_model, ref_model=None, args=dpo_config,
                              train_dataset=dpo_dataset, processing_class=tokenizer)

    print(f"Training {dpo_config.num_train_epochs} epoch(s), "
          f"{len(dpo_trainer.get_train_dataloader())} steps (2 forward passes per example)\n")
    dpo_trainer.train()

    dpo_model.save_pretrained(DPO_ADAPTER)
    print(f"\nDPO adapter saved to {DPO_ADAPTER}/")

    dpo_logs = [h for h in dpo_trainer.state.log_history if "rewards/margins" in h]
    if dpo_logs:
        margins = [h["rewards/margins"] for h in dpo_logs]
        acc = [h["rewards/accuracies"] for h in dpo_logs]
        print(f"reward margin:       {margins[0]:+.3f} -> {margins[-1]:+.3f}  (higher = prefers chosen more)")
        print(f"preference accuracy: {acc[0]:.2f} -> {acc[-1]:.2f}  (fraction of pairs ranked correctly)")

    show_answers("After DPO", dpo_model, tokenizer)

print(f"\nRun ID: {run_id}")

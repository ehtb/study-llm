# Lab

Standalone scripts that apply the concepts from the notebooks to real data and real tooling. Each script is self-contained and runnable from the command line — no notebook required.

Unlike the notebooks, which build understanding step by step, the lab scripts are meant to be run, modified, and experimented with.

## Structure

```
lab/
├── gpt_train_v1.py          # The notebook training loop as a script (Shakespeare, char tokenizer)
├── gpt_train_v2.py          # Adds cosine LR schedule + gradient clipping (smol-smoltalk, tiktoken)
├── moe_train.py             # Sparse Mixture-of-Experts GPT (Shakespeare, char tokenizer)
├── finetune_train.py        # LoRA SFT + DPO fine-tuning of TinyLlama-1.1B-Chat
├── diffusion_train.py       # Masking-diffusion LM, parallel generation (Shakespeare, char tokenizer)
├── utils/
│   ├── model.py              # Shared GPT model (imported by gpt_train_v1/v2)
│   ├── moe_model.py           # Shared MoE-GPT model (imported by moe_train.py)
│   ├── diffusion_model.py    # Shared diffusion LM (imported by diffusion_train.py)
│   ├── smoltalk_dataset.py   # Dataset loading, formatting, tokenising, batching
│   └── checkpoints.py        # Save and load model checkpoints
└── runpod/
    ├── README.md              # How to run these scripts on a RunPod GPU pod
    └── setup.sh               # One-shot setup script for a fresh pod
```

`utils/` contains reusable modules shared across scripts. Import them with `from utils.module import ...`.

Every training script accepts `--device` (`cpu` | `cuda` | `auto`, plus `mps` for `finetune_train.py`) and `--checkpoint-dir` (default `checkpoints/`, gitignored). Running on a rented GPU instead of a laptop? See [`runpod/README.md`](runpod/README.md).

## Scripts

### gpt_train_v1.py

The training loop from `notebooks/transformer.ipynb` and `notebooks/scaling.ipynb` packaged as a script — same model, same four steps, same checkpoint logic. Trains on tiny Shakespeare with a character tokenizer.

```bash
cd lab

uv run python gpt_train_v1.py                                          # fresh run, small config (CPU)
uv run python gpt_train_v1.py --block-size 256 --n-embd 384 \
    --n-heads 6 --n-layers 6 --steps 50000 --device cuda           # big config (GPU)
uv run python gpt_train_v1.py --resume <id>                            # continue a previous run
uv run python gpt_train_v1.py --resume <id> --steps 10000
```

### gpt_train_v2.py

Adds two standard training optimizations on top of `gpt_train_v1.py`:

- **Cosine LR schedule with linear warmup** (`--warmup-steps`, `--min-lr`) — ramps the learning rate up, then decays it smoothly to a floor. Reliably improves final val loss vs. a flat LR for the same step budget.
- **Gradient clipping** (`--clip-grad`, default 1.0) — rescales the gradient vector so a single bad batch can't corrupt weights.

Trains on [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) conversational data with the tiktoken BPE tokenizer.

```bash
cd lab

uv run python gpt_train_v2.py                                          # fresh run
uv run python gpt_train_v2.py --steps 10000                            # longer run
uv run python gpt_train_v2.py --resume <id>                            # continue a previous run
uv run python gpt_train_v2.py --warmup-steps 200 --clip-grad 0.5      # tune the optimizations
```

### moe_train.py

The training loop from `notebooks/beyond/1_mixture_of_experts.ipynb` packaged as a script — same MoE-GPT, same routing and load-balancing loss, same checkpoint logic. Trains on tiny Shakespeare with a character tokenizer.

```bash
cd lab

uv run python moe_train.py                                             # fresh run, 4 experts, top-1 (CPU)
uv run python moe_train.py --n-experts 8                               # more capacity, same active compute
uv run python moe_train.py --top-k 2                                   # route to 2 experts per token
uv run python moe_train.py --resume <id> --steps 10000                 # continue a previous run
```

Prints total parameters alongside *active* parameters per token (`top_k` of `n_experts`) — the number that actually determines inference cost — and each eval step prints the current expert usage distribution so you can watch routing balance (or collapse) during training.

Each run prints a short ID at startup. Use it with `--resume` to continue training in a new session — the checkpoint stores weights, optimizer state, hyperparameters, and step count so training resumes smoothly with no loss spike.

Checkpoints are saved to `lab/checkpoints/` by default (gitignored); pass `--checkpoint-dir` to save elsewhere.

### finetune_train.py

The pipeline from `notebooks/beyond/2_finetuning.ipynb` packaged as a script — same LoRA adapter, same SFT then DPO stages, same medical Q&A and preference datasets. Unlike the other scripts, this one fine-tunes a pretrained chat model (TinyLlama-1.1B-Chat) rather than training from scratch.

```bash
cd lab

uv run python finetune_train.py                              # fresh run: SFT then DPO
uv run python finetune_train.py --skip-dpo                    # SFT only
uv run python finetune_train.py --resume a3f1c2b4              # reuse a saved SFT adapter, run DPO
uv run python finetune_train.py --sft-subset-size 1000 --dpo-subset-size 400
```

Both stages only update the LoRA adapter (~0.2% of parameters); the base model stays frozen and doubles as the DPO reference policy, so no second full model copy is needed. Adapters are saved to `lab/checkpoints/finetune_train_<id>/` by default (gitignored, pass `--checkpoint-dir` to save elsewhere) — `--resume <id>` loads the saved SFT adapter to run DPO in a separate session without repeating SFT. On CUDA, the model loads in bf16 automatically (fp32 on CPU/MPS, where lower precision risks NaNs).

### diffusion_train.py

The training loop from `notebooks/beyond/3_diffusion_llms.ipynb` packaged as a script — same bidirectional diffusion LM, same random-noise-level masking objective, same checkpoint logic. Trains on tiny Shakespeare with a character tokenizer.

```bash
cd lab

uv run python diffusion_train.py                                      # fresh run, small config (CPU)
uv run python diffusion_train.py --block-size 128 --n-embd 128 --n-layers 6   # more capacity
uv run python diffusion_train.py --gen-steps 8                        # fewer denoising rounds at generation time
uv run python diffusion_train.py --resume <id> --steps 10000          # continue a previous run
```

Unlike the other scripts, generation isn't autoregressive: `generate()` starts from a block of nothing but `[MASK]` and reveals its most confident guesses a few at a time over `--gen-steps` rounds, so a whole block of characters is produced from far fewer forward passes than it has characters. The printed sample uses `_` to mark any position still masked when generation ends (only possible with very few `--gen-steps` relative to `--block-size`).

Each run prints a short ID at startup. Use it with `--resume` to continue training in a new session — the checkpoint stores weights, optimizer state, hyperparameters, and step count so training resumes smoothly with no loss spike.

Checkpoints are saved to `lab/checkpoints/` by default (gitignored); pass `--checkpoint-dir` to save elsewhere.

## Running

All scripts are run from the `lab/` directory so that `utils/` is on the Python path:

```bash
cd lab && uv run python <script>.py
```

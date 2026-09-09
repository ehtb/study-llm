# Deploying to RunPod

[RunPod](https://runpod.io) rents GPU pods by the hour. This is the fastest way to run
`moe_train.py`, `diffusion_train.py`, or `finetune_train.py` — as well as the big
configs of `gpt_train_v1.py`/`gpt_train_v2.py` — on a real GPU instead of a laptop CPU
or MPS.

This doc walks through creating a pod, setting it up, and running training so it
survives an SSH disconnect and, if you attach persistent storage, a pod restart.

## Which scripts need a GPU?

| Script | On CPU | On a RunPod GPU |
|---|---|---|
| `gpt_train_v1.py` / `gpt_train_v2.py` (small config) | Fine (~1 min) | Not necessary |
| `gpt_train_v1.py` / `gpt_train_v2.py` (big config) | Slow | Recommended |
| `moe_train.py` | Fine, a couple minutes | Recommended for `--n-experts`/`--n-layers` beyond the default |
| `diffusion_train.py` | Fine, a couple minutes | Recommended for larger `--block-size`/`--n-layers` |
| `finetune_train.py` | Impractical (loads a 1.1B-parameter model) | **Needed** |

If you only want to try the small default configs of the from-scratch scripts, you
don't need RunPod at all — this doc exists for the cases in the right-hand column.

## 1. Create a pod

1. In the RunPod console, click **Deploy** → **GPU Pod**.
2. Pick a template with CUDA + PyTorch preinstalled — the official **RunPod PyTorch**
   template (currently based on `runpod/pytorch:*-cuda12.*-devel`) works out of the box.
3. Pick a GPU. Everything in this repo is small:
   - `moe_train.py` / `diffusion_train.py` at the default config, or scaled up
     moderately (`--n-embd 256 --n-layers 6 --block-size 128`), fit comfortably on
     any card with 8GB+ VRAM (e.g. RTX A4000, RTX 3090).
   - `finetune_train.py` loads TinyLlama-1.1B — the same class of card is enough,
     with room to spare even without LoRA's memory savings.
   - There is no need for a multi-GPU pod or an H100 for anything in this repo.
4. Set **Container Disk** to at least 20GB (base image + Python deps + model/dataset
   downloads).

### Persistent storage (recommended for anything longer than a quick test)

A pod's container disk is destroyed if you **terminate** the pod (stopping and
restarting the same pod keeps it, but you lose it the moment you delete the pod or
it's reclaimed on Spot). If you want checkpoints, LoRA adapters, or the Hugging Face
model cache to survive that, attach a **Network Volume**:

1. Create a Network Volume in the same region as your pod (RunPod console → **Storage**
   → **Network Volumes**).
2. Attach it when creating the pod — it mounts at a path you choose, conventionally
   `/workspace`.
3. Point the scripts at it (see step 4 below) so training state lives on the volume,
   not the container disk.

Without a volume, everything still works — you just lose checkpoints, adapters, and
cached downloads when the pod is deleted.

## 2. Connect and set up the repo

Connect via the console's **Web Terminal**, or SSH (RunPod shows the SSH command on
the pod's detail page once it's running).

```bash
git clone <your-fork-or-this-repo-url> study-llm
cd study-llm
bash lab/runpod/setup.sh
```

`setup.sh` installs [`uv`](https://docs.astral.sh/uv/), runs `uv sync` to install
this project's dependencies (including a CUDA build of PyTorch), and prints a
confirmation that PyTorch can see the GPU. The tiny Shakespeare corpus is already
committed to the repo (`data/tinyshakespeare.txt`), so there's nothing extra to
download for the from-scratch scripts.

## 3. Point long-lived state at the volume

If you attached a Network Volume at `/workspace`, export these once per session (or
add them to `~/.bashrc` so every new shell picks them up):

```bash
export HF_HOME=/workspace/hf-cache   # relocates the Hugging Face model + dataset cache
mkdir -p /workspace/checkpoints
```

Every script in `lab/` accepts `--checkpoint-dir` (default: `lab/checkpoints/`, which
is gitignored and lives on the container disk). Pass `--checkpoint-dir
/workspace/checkpoints` to save there instead — this is what makes `--resume <id>`
useful across pod restarts, not just within one session.

`finetune_train.py` downloads TinyLlama (~2.2GB) and two datasets from the Hugging
Face Hub on first run; setting `HF_HOME` before that first run means you only pay for
that download once, even if you recreate the pod later.

## 4. Run training so it survives a disconnect

RunPod's web terminal and SSH sessions both die if your connection drops, which kills
any foreground process with them. Run inside `tmux` (preinstalled on the RunPod
PyTorch template):

```bash
tmux new -s train
cd study-llm/lab

# Sparse MoE-GPT, scaled up beyond the CPU-friendly default:
uv run python moe_train.py --device cuda --n-embd 256 --n-layers 6 --block-size 128 \
    --steps 20000 --checkpoint-dir /workspace/checkpoints

# or the diffusion LM:
uv run python diffusion_train.py --device cuda --n-embd 128 --n-layers 6 --block-size 128 \
    --steps 20000 --checkpoint-dir /workspace/checkpoints

# or fine-tuning (needs the GPU; picks up bf16 automatically):
uv run python finetune_train.py --device cuda --checkpoint-dir /workspace/checkpoints
```

Detach with `Ctrl-b` then `d` — training keeps running. Reattach any time with:

```bash
tmux attach -t train
```

Each script prints a run ID at startup; note it down (or `grep` the tmux scrollback)
so you can `--resume <id>` later, whether that's continuing training after a planned
stop or recovering from a Spot pod interruption.

## 5. Get your results off the pod

- **Read the printed samples** directly in the tmux/SSH session — every script prints
  a generated sample (or, for `finetune_train.py`, before/after answers to the same
  prompts) at the end of its run.
- **Copy files back** with `scp` (RunPod's pod page shows the SSH connection string;
  reuse it with `scp` instead of `ssh`), or RunPod's `runpodctl send`/`runpodctl
  receive` for larger transfers.
- **Keep the Network Volume** and detach the pod — the checkpoints and adapters under
  `/workspace/checkpoints` persist on the volume independent of the pod's lifetime, so
  you can delete the (billed) pod and reattach the volume to a new one later.

## 6. Shut down

GPU pods bill by the minute while running. When you're done:

- **Stop** the pod if you want to resume the exact same container later without
  reinstalling anything (container disk is preserved; you still pay a small storage
  fee, not compute).
- **Terminate** the pod once you've copied off anything on the container disk you
  care about, or if all your state lives on a Network Volume — terminating a pod does
  not delete an attached Network Volume.

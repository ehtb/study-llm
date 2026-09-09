#!/usr/bin/env bash
# Set up this repo on a fresh RunPod pod.
#
# Run once per pod, from the repo root, after cloning it onto the pod:
#
#   git clone <your-fork-or-this-repo-url> study-llm
#   cd study-llm
#   bash lab/runpod/setup.sh
#
# See lab/runpod/README.md for the full deployment walkthrough (choosing a
# GPU, attaching persistent storage, running training so it survives an SSH
# disconnect).
set -euo pipefail

echo "==> Checking for a GPU"
if ! command -v nvidia-smi &> /dev/null; then
    echo "Warning: nvidia-smi not found — this pod has no GPU attached. The from-scratch"
    echo "scripts (gpt_train_v*, moe_train, diffusion_train) still work on CPU, just slower;"
    echo "finetune_train.py needs a GPU to be practical."
else
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi

echo "==> Installing uv (Python package manager this project uses)"
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Installing project dependencies (this also pulls in torch+cuda)"
uv sync

echo "==> Verifying PyTorch sees the GPU"
uv run python -c "
import torch
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
    print('bf16 supported:', torch.cuda.is_bf16_supported())
"

cat <<'EOF'

Setup complete.

Persistent storage (only matters if you attached a Network Volume, typically
mounted at /workspace — see lab/runpod/README.md):

  export HF_HOME=/workspace/hf-cache          # cache downloaded models/datasets across restarts
  --checkpoint-dir /workspace/checkpoints     # pass this to any lab/*.py script to save there

Run training inside tmux so it survives SSH disconnects:

  tmux new -s train
  cd lab
  uv run python moe_train.py --device cuda --checkpoint-dir /workspace/checkpoints
  # detach with Ctrl-b then d; reattach later with: tmux attach -t train

EOF

"""
Diffusion language model — shared between diffusion_train.py and
notebooks/beyond/3_diffusion_llms.ipynb.

    from utils.diffusion_model import DiffusionGPT

    model = DiffusionGPT(
        vocab_size=65,
        block_size=64,
        n_embd=64,
        n_heads=4,
        n_layers=4,
        dropout=0.2,
    )
    model.to(device)

Same block structure as utils.model.GPT, with one change: attention has no
causal mask, since recovering a masked position needs context from both
directions, not just what came before it. `vocab_size` is the count of real
tokens — the model adds one more slot internally for [MASK], at id
vocab_size. See notebooks/beyond/3_diffusion_llms.ipynb for the derivation.

All config is passed explicitly; there are no module-level globals.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.model import _FeedForward


class _BidiHead(nn.Module):
    """Same as utils.model._Head, minus the causal mask: every position attends to every other."""

    def __init__(self, n_embd, head_size, dropout):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        k = self.key(x)
        q = self.query(x)
        head_size = k.shape[-1]
        wei = q @ k.transpose(-2, -1) * head_size**-0.5    # (B, T, T)
        wei = self.dropout(F.softmax(wei, dim=-1))          # no causal mask — full bidirectional attention
        v = self.value(x)
        return wei @ v                                       # (B, T, head_size)


class _BidiMultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_heads, dropout):
        super().__init__()
        head_size = n_embd // n_heads
        self.heads   = nn.ModuleList([_BidiHead(n_embd, head_size, dropout) for _ in range(n_heads)])
        self.proj    = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)    # (B, T, n_embd)
        return self.dropout(self.proj(out))                     # (B, T, n_embd)


class _BidiBlock(nn.Module):
    def __init__(self, n_embd, n_heads, dropout):
        super().__init__()
        self.sa  = _BidiMultiHeadAttention(n_embd, n_heads, dropout)
        self.ff  = _FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))   # communicate: each token gathers context, both directions
        x = x + self.ff(self.ln2(x))   # compute: each token processes what it gathered
        return x


class DiffusionGPT(nn.Module):
    """Bidirectional masking-diffusion language model — the architecture from
    notebooks/beyond/3_diffusion_llms.ipynb.

    Parameters
    ----------
    vocab_size : int    number of real tokens (a [MASK] slot is added internally at id vocab_size)
    block_size : int    sequence length trained and generated at
    n_embd     : int    embedding / residual stream width
    n_heads    : int    parallel attention heads per block
    n_layers   : int    transformer blocks stacked
    dropout    : float  fraction of activations zeroed during training
    """

    def __init__(self, vocab_size, block_size, n_embd, n_heads, n_layers, dropout):
        super().__init__()
        self.block_size = block_size
        self.mask_id    = vocab_size
        self.token_embedding    = nn.Embedding(vocab_size + 1, n_embd)   # +1 for [MASK]
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks  = nn.Sequential(*[_BidiBlock(n_embd, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f    = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size + 1)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)                                    # (B, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device)) # (T, n_embd)
        x = tok_emb + pos_emb                                                  # (B, T, n_embd)
        x = self.blocks(x)                                                     # (B, T, n_embd)
        x = self.ln_f(x)                                                       # (B, T, n_embd)
        logits = self.lm_head(x)                                               # (B, T, vocab_size+1)
        if targets is None:
            return logits, None
        mask = idx == self.mask_id                     # loss only where we hid the answer
        loss = F.cross_entropy(logits[mask], targets[mask])
        return logits, loss

    def corrupt(self, x0, t_min=0.15, t_max=1.0):
        """Forward (noising) process: mask each position independently with a random
        per-sequence probability t ~ Uniform(t_min, t_max). Returns (xt, t).

        t_min keeps every sequence at least lightly masked — an unmasked sequence
        carries no training signal, since there's nothing left to predict.
        """
        B, T = x0.shape
        t = torch.rand(B, 1, device=x0.device) * (t_max - t_min) + t_min
        mask = torch.rand(B, T, device=x0.device) < t
        xt = torch.where(mask, self.mask_id, x0)
        return xt, t

    @torch.no_grad()
    def generate(self, length, steps=32, device="cpu"):
        """Reverse (denoising) process: start from all-[MASK] and reveal the model's
        most confident guesses a few at a time over `steps` rounds, so each round's
        newly-revealed tokens become context for the next.
        """
        was_training = self.training
        self.eval()
        x = torch.full((1, length), self.mask_id, dtype=torch.long, device=device)
        revealed = torch.zeros(1, length, dtype=torch.bool, device=device)
        n_per_step = max(1, length // steps)

        for _ in range(steps):
            logits, _ = self(x)
            probs = F.softmax(logits, dim=-1)
            confidence, guess = probs.max(dim=-1)
            confidence = confidence.masked_fill(revealed, -1.0)   # never re-pick an already-revealed slot

            k = min(n_per_step, (~revealed).sum().item())
            if k == 0:
                break
            reveal_now = confidence[0].topk(k).indices
            x[0, reveal_now] = guess[0, reveal_now]
            revealed[0, reveal_now] = True

        if was_training:
            self.train()
        return x

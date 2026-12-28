"""
MoE-GPT language model — shared between moe_train.py and notebooks/beyond/1_mixture_of_experts.ipynb.

    from utils.moe_model import MoEGPT

    model = MoEGPT(
        vocab_size=65,
        block_size=32,
        n_embd=64,
        n_heads=4,
        n_layers=4,
        dropout=0.2,
        n_experts=4,
        top_k=1,
        aux_coef=0.01,
    )
    model.to(device)

Same attention and residual structure as utils.model.GPT — the only change is the
feed-forward sublayer, which is replaced by a bank of experts with a learned router.
See notebooks/beyond/1_mixture_of_experts.ipynb for the derivation.

All config is passed explicitly; there are no module-level globals.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.model import _Head, _MultiHeadAttention


class _Expert(nn.Module):
    """One expert — same shape as the dense feed-forward sublayer in utils.model.GPT."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class SparseMoE(nn.Module):
    """Top-k routed mixture of experts, replacing a single dense feed-forward.

    A linear router scores every token against n_experts. Each token is sent to its
    top_k highest-scoring experts (top_k=1 is the Switch Transformer setup); their
    outputs are combined with softmax weights renormalised over just those k experts.
    With top_k=1 the single output is scaled by its router probability instead, as in
    the Switch Transformer, so that the router gets a gradient from the prediction loss.
    Only the routed tokens run through each expert, so compute per token stays at
    top_k expert-forwards regardless of n_experts — the extra experts add capacity
    (parameters), not cost (FLOPs).

    Returns (output, aux_loss, counts):
      aux_loss — Switch-style load-balancing loss (n_experts * sum_e f_e * P_e),
                 minimised when routing is uniform across experts. f_e (hard token
                 counts) is a constant weight; only P_e (mean softmax probability)
                 carries gradient. Without this term the router tends to collapse
                 onto a handful of favourite experts early in training.
      counts   — token count routed to each expert, for logging/inspection.
    """

    def __init__(self, n_embd, n_experts, top_k, dropout):
        super().__init__()
        assert 1 <= top_k <= n_experts
        self.n_experts = n_experts
        self.top_k     = top_k
        self.experts   = nn.ModuleList([_Expert(n_embd, dropout) for _ in range(n_experts)])
        self.router    = nn.Linear(n_embd, n_experts, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.view(-1, C)                                     # (N, C)  N = B*T
        logits = self.router(x_flat)                               # (N, E)
        probs  = F.softmax(logits, dim=-1)                          # (N, E) full distribution
        topk_val, topk_idx = probs.topk(self.top_k, dim=-1)         # (N, k) each
        if self.top_k == 1:
            # Renormalising one value gives v / v = 1, a constant with no gradient, and the
            # router would learn nothing from the prediction loss. Keep the probability itself.
            topk_gate = topk_val
        else:
            topk_gate = topk_val / topk_val.sum(dim=-1, keepdim=True)   # renormalise over selected k

        out    = torch.zeros_like(x_flat)
        counts = torch.zeros(self.n_experts, device=x.device)
        for e in range(self.n_experts):
            mask = topk_idx == e                                    # (N, k) bool
            if not mask.any():
                continue
            tok, slot = mask.nonzero(as_tuple=True)
            y = self.experts[e](x_flat[tok])
            out.index_add_(0, tok, y * topk_gate[tok, slot].unsqueeze(-1))
            counts[e] = mask.sum()

        f = counts / counts.sum()
        P = probs.mean(dim=0)
        aux_loss = self.n_experts * (f * P).sum()

        return out.view(B, T, C), aux_loss, counts


class _MoEBlock(nn.Module):
    def __init__(self, n_embd, n_heads, block_size, dropout, n_experts, top_k):
        super().__init__()
        self.sa  = _MultiHeadAttention(n_embd, n_heads, block_size, dropout)
        self.moe = SparseMoE(n_embd, n_experts, top_k, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))                # communicate: each token gathers context
        moe_out, aux_loss, counts = self.moe(self.ln2(x))
        x = x + moe_out                              # compute: routed experts process what it gathered
        return x, aux_loss, counts


class MoEGPT(nn.Module):
    """Sparse mixture-of-experts GPT — the architecture from notebooks/beyond/1_mixture_of_experts.ipynb.

    Identical attention and residual structure to utils.model.GPT; the dense
    feed-forward sublayer is replaced by SparseMoE in every block.

    Parameters
    ----------
    vocab_size : int    number of distinct tokens
    block_size : int    maximum context length (also sets the causal mask size)
    n_embd     : int    embedding / residual stream width
    n_heads    : int    parallel attention heads per block
    n_layers   : int    transformer blocks stacked
    dropout    : float  fraction of activations zeroed during training
    n_experts  : int    experts per block
    top_k      : int    experts routed to per token (1 = Switch Transformer)
    aux_coef   : float  weight of the load-balancing loss added to cross-entropy
    """

    def __init__(self, vocab_size, block_size, n_embd, n_heads, n_layers, dropout,
                 n_experts, top_k, aux_coef=0.01):
        super().__init__()
        self.block_size = block_size
        self.n_experts  = n_experts
        self.aux_coef   = aux_coef
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks  = nn.ModuleList([
            _MoEBlock(n_embd, n_heads, block_size, dropout, n_experts, top_k)
            for _ in range(n_layers)
        ])
        self.ln_f    = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)                                    # (B, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device)) # (T, n_embd)
        x = tok_emb + pos_emb                                                  # (B, T, n_embd)

        total_aux   = x.new_zeros(())
        total_counts = torch.zeros(self.n_experts, device=idx.device)
        for block in self.blocks:
            x, aux_loss, counts = block(x)
            total_aux    = total_aux + aux_loss
            total_counts = total_counts + counts

        x = self.ln_f(x)                                                       # (B, T, n_embd)
        logits = self.lm_head(x)                                               # (B, T, vocab_size)
        if targets is None:
            return logits, None, total_counts
        B, T, C = logits.shape
        ce = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        loss = ce + self.aux_coef * total_aux
        return logits, loss, total_counts

    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs  = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx

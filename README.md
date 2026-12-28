# Large Language Models from First Principles

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

A hands-on study of how large language models work, built from scratch: from a single gradient to a fine-tuned assistant.

## Notebooks

### Foundational

The prerequisites for every course. Two notebooks that build the shared mechanics from scratch in pure Python, before any domain-specific content appears.

#### 1. [ML Foundations](notebooks/foundational/1_foundations.ipynb) — The Learning Paradigm

Establish the vocabulary and mechanics of machine learning before any neural networks appear. Train a linear model on toy house prices using gradient descent written in pure Python. See overfitting happen in real time with a polynomial model, then measure it with a train/val split. Finish with logistic regression and binary cross-entropy.

**You'll learn:** The four-step training loop (predict, score, assign blame, nudge) that every subsequent notebook reuses. Why gradients are the nudge signal and what their sign and magnitude mean. Why validation loss is the only honest measure of performance. How sigmoid squashes any score to a probability.

#### 2. [Neural Networks](notebooks/foundational/2_neural_net.ipynb) — Autograd and Backpropagation

Build an autograd engine around a single number, derive backpropagation from the chain rule, and train a hand-written MLP to classify two rings of points. Everything after this is the same four-step loop — **predict, score, assign blame, nudge** — applied to bigger models.

**You'll learn:** Why gradients accumulate with `+=`, how ReLU acts as a gradient gate, why learning rates decay, and what makes a layer "dead." The `Value` class here is PyTorch's tensor in miniature.

---

### Course 1 — Building a GPT from Scratch

Build a modern language model, component by component. Each notebook removes one abstraction and replaces it with working code.

#### 1. [Embeddings](notebooks/gpt/1_embeddings.ipynb) — The First Language Model

Scalars become tensors (verified to be the same autograd engine on the exact `(a+b)*b` example), and characters become learned vectors via an embedding table. An MLP trained on 8 characters of Shakespeare beats the bigram baseline, then hits a wall: its fixed context cannot scale. Along the way, cross-entropy, MSE and L2 regularization all turn out to come from maximum likelihood.

**You'll learn:** Why raw token IDs can't be fed to networks, why one-hot encoding is correct but a dead end, the `one_hot(i) @ W == W[i]` identity, why untrained loss equals `-log(1/vocab_size)`, and the three structural reasons this MLP architecture fails to scale. **That wall is why attention exists.**

#### 2. [Transformer](notebooks/gpt/2_transformer.ipynb) — Attention from Scratch

Starting from a bigram baseline, invent attention one step at a time — uniform averaging, learned queries/keys/values, multiple heads, feed-forward layers, residual connections — and stack them into a full GPT that writes recognizable Shakespeare.

**You'll learn:** How attention computes data-dependent weights, why Q/K dot products measure relevance, what multiple heads buy you, why residuals and LayerNorm matter, and how the whole architecture composes into something that can model long-range dependencies.

#### 3. [Modern GPT](notebooks/gpt/3_modern_gpt.ipynb) — Six Improvements That Matter

The GPT from notebook 2 is the 2020 baseline. Every production model since — Llama, Mistral, Gemma — applies six improvements. This notebook adds them one at a time: RMSNorm, Flash Attention, Rotary Positional Embeddings (RoPE), Group-Query Attention (GQA), a KV cache for fast generation, and BPE tokenisation. All six run on CPU.

**You'll learn:** Why RMSNorm drops the centering step without losing quality. How Flash Attention achieves O(T) memory instead of O(T²). How RoPE encodes relative position via rotation of Q and K. How GQA reduces the KV cache by sharing key/value heads. How a KV cache turns O(T²) generation into O(T).

---

### Course 2 — Beyond the Base GPT

Three independent extensions of Course 1's GPT (a new sublayer, a new training pipeline, a new generation mechanism), plus two notebooks on the tools around the model (how to evaluate it and how to optimize it) and a lab for designing your own. Each notebook assumes only Course 1, not the others in this course, so they can be read in any order.

#### 1. [Mixture of Experts](notebooks/beyond/1_mixture_of_experts.ipynb) — Sparse Compute at Scale

Builds on Course 1's transformer block. One idea, developed to a working model: replace a single dense feed-forward layer with many narrow ones and a router that picks a few per token — more parameters, without more compute per token. An expert turns out to be nothing new — just the same `FeedForward` from Course 1, replicated. The notebook builds up from there: a router that scores tokens against experts, a dense (soft) mixture that proves the gating mechanism but saves no compute, then sparse top-k routing that actually skips unselected experts. Training an unbalanced router shows the classic MoE failure mode — routing collapse — live, motivates the Switch Transformer's auxiliary load-balancing loss, and finishes with a three-way comparison (dense-narrow vs. dense-wide vs. sparse MoE) on tiny Shakespeare.

**You'll learn:** Why a dense mixture-of-experts doesn't save any compute. How top-k routing decouples parameter count from compute cost. Why routers collapse onto a handful of favourite experts without help, and how the auxiliary load-balancing loss fixes it. The difference between a model's total parameters and its active parameters per token — the number that actually matters for MoE's cost-quality tradeoff.

#### 2. [Fine-tuning and RL](notebooks/beyond/2_finetuning.ipynb) — From Predictor to Assistant

Builds on Course 1's GPT. Takes a pretrained model — a fluent but unusable next-token predictor — and turns it into an assistant. The GPT from Course 1 is a next-token predictor; to turn it into a useful assistant, it undergoes fine-tuning — but fine-tuning is not one thing. This notebook walks the full pipeline: Supervised Fine-Tuning (SFT) teaches the model the format of helpful responses through imitation; Reinforcement Learning from Human Feedback (RLHF) then aligns it to human preferences using reward signals rather than labels. Direct Preference Optimization (DPO) is shown as a simpler alternative that skips the reward model entirely.

**You'll learn:** Why pre-training alone produces a knowledgeable but unusable model. How SFT differs from RL — one is pattern matching, the other is learning from feedback. How a reward model is trained and used. Why DPO can replace PPO for preference alignment. How LoRA adapts massive models by training only low-rank residuals — on a MacBook. You write a LoRA layer by hand, compare its error with the best the SVD allows, and check it against the `peft` library.

#### 3. [Diffusion LLMs](notebooks/beyond/3_diffusion_llms.ipynb) — Generating Many Tokens at Once

Builds on Course 1's GPT. Every model built so far generates autoregressively: one token per forward pass, strictly left to right. This notebook builds the alternative from scratch — discrete (masking) diffusion, the mechanism behind LLaDA, Mercury, and Gemini Diffusion. A bidirectional model, trained to fill in randomly masked characters at every noise level, generates a full block of tiny Shakespeare through iterative parallel unmasking instead of one character at a time.

**You'll learn:** Why autoregressive generation is sequential by construction, not by a missing optimization. How discrete diffusion replaces Gaussian noise with a `[MASK]` token. Why the denoiser needs bidirectional attention where a GPT needs a causal mask. How reveal-the-confident-guesses sampling turns `T` sequential steps into `S` parallel ones — and what that trade costs in quality.

#### 4. [Evaluation](notebooks/beyond/4_evaluation.ipynb): Is That Difference Real?

Takes a dense GPT and a Mixture of Experts variant whose validation losses differ by 0.014, and asks whether the gap means anything. Builds the tools to answer that from scratch: standard errors, the bootstrap, paired comparisons, and a permutation test over repeated training runs. The first gap turns out to be noise. A second one, from an MoE whose router can learn, turns out to be real. Then it checks whether the model's probabilities can be trusted, using a reliability diagram and temperature scaling.

**You'll learn:** How to put an error bar on a validation loss. Why comparing models on the same data is so much sharper. Why two random seeds can give confident and opposite answers, and how many runs a claim about a method needs. Why picking the best of 20 variants misleads you. How accuracy can hide an overconfident model.

#### 5. [Optimizers](notebooks/beyond/5_optimizers.ipynb): From Gradient Descent to AdamW

Opens the box that every notebook since the transformer has used. Starts with gradient descent stuck in a narrow valley and adds one idea at a time (momentum, per-parameter step sizes, bias correction, decoupled weight decay) until the result matches `torch.optim.AdamW`. Covers warmup and gradient clipping, then compares all the optimizers on a small language model, each at its own best learning rate.

**You'll learn:** Why curvature sets a speed limit on the learning rate. Why Adam's first step would be 3 times too large without bias correction. What the W in AdamW fixes. Why optimizers have to be compared at their own best learning rates.

#### 6. [Design Your Own LLM](notebooks/beyond/6_design_your_own_llm.ipynb): An Architecture Lab

A test bench for your own ideas. The notebook supplies a small language model with replaceable parts, three tests that show what a design can and can't do, and a check that catches models peeking at the next token. You start by breaking a GPT one part at a time, follow one worked example (attention that runs on a fixed-size memory), and then take on design challenges, with hints if you want them.

**You'll learn:** Which parts of a transformer block a small model can do without, and which it can't. Why a single loss number hides what a model is unable to do. How linear attention turns into a recurrent network. How to run an architecture experiment: predict, test, confirm over several seeds, and log what you learned.

## Lab

Standalone scripts that apply notebook concepts to real-world data — runnable from the command line, no notebook required. See [lab/README.md](lab/README.md) for details, or [lab/runpod/README.md](lab/runpod/README.md) to run them on a rented GPU pod instead of a laptop.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Setup

```bash
uv sync
```

## Run

```bash
uv run jupyter notebook
```

## License

MIT — see [LICENSE](LICENSE).

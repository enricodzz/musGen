"""Sampling: KV cache, sliding context window, TSD grammar mask, classifier-free guidance.

The condition prefix always stays at the start of the context. When the context is full, the
window is cut back to the last ``keep`` music tokens, starting at a TimeShift token like the
training windows do.
"""

from __future__ import annotations

import numpy as np
import torch

from ..training.data import DURATION, PITCH, TIMESHIFT, VELOCITY, TokenInfo

START = 0  # state before the first music token (after the prefix or BOS)


class TSDGrammar:
    """Allowed next token types in TSD: TimeShift* (Pitch Velocity Duration)+ ..., EOS after a Duration."""

    def __init__(self, info: TokenInfo, model_vocab: int, device="cpu"):
        kind = torch.zeros(model_vocab, dtype=torch.long)
        kind[: info.size] = torch.from_numpy(info.kind.astype(np.int64))

        def allow(*kinds, eos=False):
            m = torch.zeros(model_vocab, dtype=torch.bool)
            for k in kinds:
                m |= kind == k
            if eos:
                m[info.eos_id] = True
            return m

        self.allowed = torch.stack([
            allow(TIMESHIFT, PITCH),  # start
            allow(TIMESHIFT, PITCH),  # after TimeShift
            allow(VELOCITY),  # after Pitch
            allow(DURATION),  # after Velocity
            allow(TIMESHIFT, PITCH, eos=True),  # after Duration
        ]).to(device)
        self.kind = kind.tolist()

    def state_after(self, token: int) -> int:
        return self.kind[token] if token < len(self.kind) else START


def _sample(logits: torch.Tensor, temperature: float, top_p: float, generator) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, idx = torch.sort(probs, descending=True)
        sorted_p[(torch.cumsum(sorted_p, dim=-1) - sorted_p) > top_p] = 0.0
        probs = torch.zeros_like(probs).scatter_(-1, idx, sorted_p)
    return int(torch.multinomial(probs, 1, generator=generator))


def _sample_batch(logits: torch.Tensor, temperature: float, top_p: float, generator) -> torch.Tensor:
    """One token per row of ``logits`` (B, V)."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, idx = torch.sort(probs, descending=True, dim=-1)
        sorted_p[(torch.cumsum(sorted_p, dim=-1) - sorted_p) > top_p] = 0.0
        probs = torch.zeros_like(probs).scatter_(-1, idx, sorted_p)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate_batch(model, conds: list[list[int]], n_tokens: int, grammar: TSDGrammar,
                   temperature: float = 1.0, top_p: float = 0.95, cfg_scale: float = 1.0,
                   uncond: list[int] | None = None, primer: list[int] | None = None,
                   eos_id: int | None = None, seed: int | None = None) -> list[list[int]]:
    """Exactly ``n_tokens`` music tokens for every condition prefix in ``conds``, all at once.

    Meant for evaluation sets of equal-length excerpts: there is no sliding window (prefix,
    primer and ``n_tokens`` must fit into the context) and ``eos_id`` is never sampled.
    """
    model.eval()
    device = next(model.parameters()).device
    B, P = len(conds), len(conds[0])
    primer = list(primer or [])
    if any(len(c) != P for c in conds):
        raise ValueError("all condition prefixes must have the same length")
    if P + len(primer) + n_tokens > model.cfg.context:
        raise ValueError(f"{P + len(primer) + n_tokens} tokens do not fit into context {model.cfg.context}")
    use_cfg = cfg_scale != 1.0
    if use_cfg and (uncond is None or len(uncond) != P):
        raise ValueError("classifier-free guidance needs an unconditional prefix of the same length")
    rows = [list(c) + primer for c in conds] + ([list(uncond) + primer] * B if use_cfg else [])
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    allowed = grammar.allowed.clone()
    if eos_id is not None:
        allowed[:, eos_id] = False
    kind = torch.tensor(grammar.kind, device=device)
    state = torch.full((B,), grammar.state_after(primer[-1]) if primer else START, dtype=torch.long, device=device)

    logits, cache = model(torch.tensor(rows, device=device), use_cache=True)
    logits = logits[:, -1].float()
    out = torch.empty((B, n_tokens), dtype=torch.long, device=device)
    for t in range(n_tokens):
        mixed = logits[B:] + cfg_scale * (logits[:B] - logits[B:]) if use_cfg else logits
        token = _sample_batch(mixed.masked_fill(~allowed[state], float("-inf")), temperature, top_p, generator)
        out[:, t] = token
        state = kind[token]
        if t + 1 < n_tokens:
            step = torch.cat([token, token]) if use_cfg else token
            logits, cache = model(step[:, None], cache=cache, use_cache=True)
            logits = logits[:, -1].float()
    return out.tolist()


@torch.no_grad()
def generate(model, cond: list[int], max_new_tokens: int, primer: list[int] | None = None,
             grammar: TSDGrammar | None = None, temperature: float = 1.0, top_p: float = 0.95,
             cfg_scale: float = 1.0, uncond: list[int] | None = None, eos_id: int | None = None,
             keep: int | None = None, seed: int | None = None, timeshift_ids: set | None = None,
             stop_seconds: float | None = None, seconds_per_token: list[float] | None = None) -> list[int]:
    """Sample music tokens after the condition prefix ``cond`` (and an optional ``primer``,
    e.g. ``[BOS]`` to start a piece or the tokens of an existing excerpt).

    With ``cfg_scale != 1`` the logits are ``uncond + cfg_scale * (cond - uncond)``, where the
    unconditional branch uses the prefix ``uncond`` (same length as ``cond``, usually all ANY).
    With ``stop_seconds`` (and ``seconds_per_token``) sampling stops before the first time
    shift that would move past that point in time.
    """
    model.eval()
    device = next(model.parameters()).device
    ctx = model.cfg.context
    use_cfg = cfg_scale != 1.0
    if use_cfg and (uncond is None or len(uncond) != len(cond)):
        raise ValueError("classifier-free guidance needs an unconditional prefix of the same length")
    heads = [list(cond)] + ([list(uncond)] if use_cfg else [])
    P = len(cond)
    keep = keep or (ctx - P) // 2
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)

    def prefill(window):
        seq = torch.tensor([h + window for h in heads], device=device)
        logits, cache = model(seq, use_cache=True)
        return logits[:, -1].float(), cache, P + len(window)

    def cut(music):
        window = music[-keep:]
        if timeshift_ids:
            first = next((i for i, t in enumerate(window) if t in timeshift_ids), 0)
            window = window[first:]
        return window

    music = list(primer or [])
    logits, cache, length = prefill(music if P + len(music) <= ctx else cut(music))
    state = grammar.state_after(music[-1]) if (grammar and music) else START
    out = []
    elapsed = 0.0
    for _ in range(max_new_tokens):
        mixed = logits[1] + cfg_scale * (logits[0] - logits[1]) if use_cfg else logits[0]
        if grammar is not None:
            mixed = mixed.masked_fill(~grammar.allowed[state], float("-inf"))
        token = _sample(mixed, temperature, top_p, generator)
        if eos_id is not None and token == eos_id:
            break
        if seconds_per_token is not None and token < len(seconds_per_token):
            elapsed += seconds_per_token[token]
            if stop_seconds is not None and elapsed >= stop_seconds:
                break
        out.append(token)
        music.append(token)
        if grammar is not None:
            state = grammar.state_after(token)
        if length + 1 > ctx:
            logits, cache, length = prefill(cut(music))
        else:
            step = torch.full((len(heads), 1), token, dtype=torch.long, device=device)
            logits, cache = model(step, cache=cache, use_cache=True)
            logits = logits[:, -1].float()
            length += 1
    return out

"""Sampling: KV cache, sliding context window, TSD grammar mask, classifier-free guidance.

The condition prefix always stays at the start of the context. When the context is full, the
window is cut back to the last ``keep`` music tokens, starting at a TimeShift token like the
training windows do.

Segment conditions: with ``controls`` (a function segment -> control token ids) the sampler opens
segment 0 with its controls and inserts the controls of segment k right after the sampled
TimeShift that reaches k * ``segment_ticks``, exactly where training puts them. Time is counted in
integer ticks. The unconditional CFG branch gets ``uncond_controls`` at the same positions. A
primer with music (e.g. the opening of a real piece) gets its controls the same way. When
``generate`` cuts the context, it rebuilds the window like a training window: segments count
from the window start, each opened by the controls of the piece segment its middle falls in.
Control tokens are never sampled and are not part of the returned music tokens.

``SilenceLimit`` optionally forbids TimeShifts that would leave too long a stretch without any
sounding note.
"""

from __future__ import annotations

from typing import Callable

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


class SilenceLimit:
    """Forbids TimeShifts that would leave more than ``max_seconds`` with no note sounding.

    A note sounds from its onset for its duration (the sustain pedal is baked into the durations).
    A TimeShift may reach at most ``end of the last sounding note + max_seconds``; with every
    TimeShift forbidden the next token is a note (or EOS). The silence before the first note
    counts as well.
    """

    def __init__(self, info: TokenInfo, max_seconds: float, model_vocab: int, device="cpu"):
        ts = np.zeros(model_vocab, np.int64)
        ts[: info.size] = info.timeshift_ticks
        self.ts = torch.from_numpy(ts).to(device)
        self.is_ts = self.ts > 0
        self.max_ticks = int(round(max_seconds / info.sec_per_tick))
        self.kind, self.ticks, self.size = info.kind.tolist(), info.ticks.tolist(), info.size

    @staticmethod
    def start() -> list[int]:
        return [0, 0, 0]  # now, onset of the note being written, end of the last sounding note

    def update(self, state: list[int], token: int) -> None:
        if token >= self.size:
            return
        kind = self.kind[token]
        if kind == TIMESHIFT:
            state[0] += self.ticks[token]
        elif kind == PITCH:
            state[1] = state[0]
        elif kind == DURATION:
            state[2] = max(state[2], state[1] + self.ticks[token])

    def forbidden(self, state: list[int]) -> torch.Tensor:
        return self.is_ts & (self.ts > state[2] + self.max_ticks - state[0])


def _head_length(primer: list[int], kinds) -> int:
    """Leading special tokens (BOS) of a primer; segment 0 opens after them. Without a grammar
    the whole primer counts as head (no music in it)."""
    if kinds is None:
        return len(primer)
    n = 0
    while n < len(primer) and kinds[primer[n]] == START:
        n += 1
    return n


def _layout(lead, music, after, start, origin, segment_ticks, controls, uncond_controls):
    """(cond, uncond) columns of a window over ``music[start:]``, laid out like a training window.

    ``after[i]`` is the time in ticks after ``music[i]`` since the piece start. The window's
    segments count from ``origin``, the time before ``music[start]``. Window segment j is opened
    by the controls of the piece segment that holds its middle (segment j itself when origin is 0).
    Returns the columns and the window segment of the last token.
    """
    def opening(j):
        k = (origin + j * segment_ticks + segment_ticks // 2) // segment_ticks
        return list(zip(controls(k), uncond_controls(k)))

    cols = [(t, t) for t in lead] + opening(0)
    segment = 0
    for i in range(start, len(music)):
        cols.append((music[i], music[i]))
        j = (after[i] - origin) // segment_ticks
        if j > segment:
            segment = j
            cols += opening(j)
    return cols, segment


def _timeline(music, ticks_per_token) -> list[int]:
    """Time in ticks after every token since the start."""
    after, t = [], 0
    for token in music:
        t += int(ticks_per_token[token]) if token < len(ticks_per_token) else 0
        after.append(t)
    return after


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


def _generator(device, seed):
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator


@torch.no_grad()
def generate_batch(model, conds: list[list[int]], n_tokens: int, grammar: TSDGrammar,
                   temperature: float = 1.0, top_p: float = 0.95, cfg_scale: float = 1.0,
                   uncond: list[int] | None = None, primer: list[int] | None = None,
                   eos_id: int | None = None, seed: int | None = None,
                   controls: Callable[[int], list[int]] | None = None,
                   uncond_controls: Callable[[int], list[int]] | None = None,
                   segment_ticks: int | None = None, ticks_per_token=None) -> list[list[int]]:
    """``n_tokens`` music tokens for every condition prefix in ``conds``, all at once.

    Meant for evaluation sets of equal-length excerpts: there is no sliding window and ``eos_id``
    is never sampled. Without ``controls`` prefix, primer and ``n_tokens`` must fit into the
    context. With ``controls`` (segment layout) the inserted control tokens also take room; a row
    that reaches the end of the context stops early and returns fewer tokens.
    """
    model.eval()
    device = next(model.parameters()).device
    B, P = len(conds), len(conds[0])
    primer = list(primer or [])
    if any(len(c) != P for c in conds):
        raise ValueError("all condition prefixes must have the same length")
    use_cfg = cfg_scale != 1.0
    if use_cfg and (uncond is None or len(uncond) != P):
        raise ValueError("classifier-free guidance needs an unconditional prefix of the same length")
    if controls is not None:
        return _generate_batch_segments(model, conds, n_tokens, grammar, temperature, top_p, cfg_scale, uncond,
                                        primer, eos_id, seed, controls, uncond_controls, segment_ticks, ticks_per_token)
    if P + len(primer) + n_tokens > model.cfg.context:
        raise ValueError(f"{P + len(primer) + n_tokens} tokens do not fit into context {model.cfg.context}")
    rows = [list(c) + primer for c in conds] + ([list(uncond) + primer] * B if use_cfg else [])
    generator = _generator(device, seed)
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


def _generate_batch_segments(model, conds, n_tokens, grammar, temperature, top_p, cfg_scale, uncond, primer,
                             eos_id, seed, controls, uncond_controls, segment_ticks, ticks_per_token):
    """generate_batch for the segment layout: every row inserts its control tokens itself.

    All rows advance one position per step. A row that just entered a new segment feeds its two
    control tokens over the next steps instead of its samples; its grammar state stays as after
    the TimeShift.
    """
    device = next(model.parameters()).device
    B = len(conds)
    use_cfg = cfg_scale != 1.0
    uncond_controls = uncond_controls or controls
    ticks = list(ticks_per_token)
    head = _head_length(primer, grammar.kind)
    music = primer[head:]
    after = _timeline(music, ticks)
    cols, primer_segment = _layout(primer[:head], music, after, 0, 0, segment_ticks, controls, uncond_controls)
    rows = [list(c) + [col[0] for col in cols] for c in conds]
    if use_cfg:
        rows += [list(uncond) + [col[1] for col in cols]] * B
    budget = model.cfg.context - len(rows[0])
    if budget <= 0:
        raise ValueError("prefix, primer and controls do not fit into the context")
    generator = _generator(device, seed)
    allowed = grammar.allowed.clone()
    if eos_id is not None:
        allowed[:, eos_id] = False
    state = [grammar.state_after(primer[-1]) if primer else START] * B  # on the CPU: rows change one by one

    out = [[] for _ in range(B)]
    pending = [[] for _ in range(B)]  # (cond, uncond) control tokens still to feed
    elapsed, segment = [after[-1] if after else 0] * B, [primer_segment] * B
    logits, cache = model(torch.tensor(rows, device=device), use_cache=True)
    logits = logits[:, -1].float()
    for step in range(budget):
        mixed = logits[B:] + cfg_scale * (logits[:B] - logits[B:]) if use_cfg else logits
        mask = allowed[torch.tensor(state, device=device)]
        sampled = _sample_batch(mixed.masked_fill(~mask, float("-inf")), temperature, top_p, generator).tolist()
        feed_c, feed_u = list(sampled), list(sampled)
        for r in range(B):
            if pending[r]:
                feed_c[r], feed_u[r] = pending[r].pop(0)
                continue
            if len(out[r]) >= n_tokens:  # finished: idle on a timeless prefix token until all rows are done
                feed_c[r], feed_u[r] = conds[r][0], (uncond or conds[r])[0]
                continue
            token = sampled[r]
            out[r].append(token)
            state[r] = grammar.kind[token]
            elapsed[r] += ticks[token] if token < len(ticks) else 0
            if elapsed[r] // segment_ticks > segment[r]:
                segment[r] = elapsed[r] // segment_ticks
                pending[r] = list(zip(controls(segment[r]), uncond_controls(segment[r])))
        if all(len(o) >= n_tokens for o in out) or step + 1 == budget:
            break
        feed = torch.tensor(feed_c + (feed_u if use_cfg else []), device=device)
        logits, cache = model(feed[:, None], cache=cache, use_cache=True)
        logits = logits[:, -1].float()
    return out


@torch.no_grad()
def generate(model, cond: list[int], max_new_tokens: int, primer: list[int] | None = None,
             grammar: TSDGrammar | None = None, temperature: float = 1.0, top_p: float = 0.95,
             cfg_scale: float = 1.0, uncond: list[int] | None = None, eos_id: int | None = None,
             keep: int | None = None, seed: int | None = None, timeshift_ids: set | None = None,
             stop_seconds: float | None = None, seconds_per_token: list[float] | None = None,
             controls: Callable[[int], list[int]] | None = None,
             uncond_controls: Callable[[int], list[int]] | None = None,
             segment_ticks: int | None = None, ticks_per_token=None,
             silence: SilenceLimit | None = None) -> list[int]:
    """Sample music tokens after the condition prefix ``cond`` (and an optional ``primer``,
    e.g. ``[BOS]`` to start a piece, followed by the tokens of an existing opening).

    With ``cfg_scale != 1`` the logits are ``uncond + cfg_scale * (cond - uncond)``, where the
    unconditional branch uses the prefix ``uncond`` (same length as ``cond``, usually all ANY).
    With ``stop_seconds`` (and ``seconds_per_token``) sampling stops before the first time
    shift that would move past that point in time (counted after the primer). With ``controls``
    the segment controls are inserted (see the module docstring); the returned tokens are music
    only. ``silence`` limits stretches without a sounding note.
    """
    model.eval()
    device = next(model.parameters()).device
    ctx = model.cfg.context
    use_cfg = cfg_scale != 1.0
    if use_cfg and (uncond is None or len(uncond) != len(cond)):
        raise ValueError("classifier-free guidance needs an unconditional prefix of the same length")
    if controls is not None:
        return _generate_segments(model, cond, max_new_tokens, list(primer or []), grammar, temperature, top_p,
                                  cfg_scale, uncond, eos_id, keep, seed, stop_seconds, seconds_per_token,
                                  controls, uncond_controls or controls, segment_ticks, ticks_per_token, silence)
    heads = [list(cond)] + ([list(uncond)] if use_cfg else [])
    P = len(cond)
    keep = keep or (ctx - P) // 2
    generator = _generator(device, seed)

    def prefill(window):
        seq = torch.tensor([h + [col[i] for col in window] for i, h in enumerate(heads)], device=device)
        logits, cache = model(seq, use_cache=True)
        return logits[:, -1].float(), cache, P + len(window)

    def cut(music):
        window = music[-keep:]
        if timeshift_ids:
            first = next((i for i, col in enumerate(window) if col[0] in timeshift_ids), 0)
            window = window[first:]
        return window

    music = [(t, t) for t in (primer or [])]
    logits, cache, length = prefill(music if P + len(music) <= ctx else cut(music))
    primer_last = (primer or [None])[-1]
    state = grammar.state_after(primer_last) if (grammar and primer_last is not None) else START
    quiet = _silence_state(silence, primer)
    out = []
    elapsed = 0.0

    def feed(tok_c, tok_u):
        nonlocal logits, cache, length
        music.append((tok_c, tok_u))
        if length + 1 > ctx:
            logits, cache, length = prefill(cut(music))
        else:
            step = torch.tensor([[tok_c], [tok_u]][: len(heads)], dtype=torch.long, device=device)
            logits, cache = model(step, cache=cache, use_cache=True)
            logits = logits[:, -1].float()
            length += 1

    for _ in range(max_new_tokens):
        mixed = logits[1] + cfg_scale * (logits[0] - logits[1]) if use_cfg else logits[0]
        if grammar is not None:
            mixed = mixed.masked_fill(~grammar.allowed[state], float("-inf"))
        if silence is not None:
            mixed = mixed.masked_fill(silence.forbidden(quiet), float("-inf"))
        token = _sample(mixed, temperature, top_p, generator)
        if eos_id is not None and token == eos_id:
            break
        if seconds_per_token is not None and token < len(seconds_per_token):
            elapsed += seconds_per_token[token]
            if stop_seconds is not None and elapsed >= stop_seconds:
                break
        out.append(token)
        if grammar is not None:
            state = grammar.state_after(token)
        if silence is not None:
            silence.update(quiet, token)
        feed(token, token)
    return out


def _silence_state(silence: SilenceLimit | None, primer) -> list[int] | None:
    if silence is None:
        return None
    state = silence.start()
    for token in primer or []:
        silence.update(state, token)
    return state


def _generate_segments(model, cond, max_new_tokens, primer, grammar, temperature, top_p, cfg_scale, uncond,
                       eos_id, keep, seed, stop_seconds, seconds_per_token, controls, uncond_controls,
                       segment_ticks, ticks_per_token, silence):
    """``generate`` for the segment layout.

    The music (primer music and sampled tokens) is kept apart from the control tokens. Until the
    context is full the window holds the whole piece with its segments counted from the start.
    A cut keeps about the last ``keep`` music tokens from a TimeShift on and rebuilds the window
    like a training window (see :func:`_layout`).
    """
    device = next(model.parameters()).device
    ctx = model.cfg.context
    use_cfg = cfg_scale != 1.0
    heads = [list(cond)] + ([list(uncond)] if use_cfg else [])
    P = len(cond)
    keep = keep or (ctx - P) // 2
    generator = _generator(device, seed)
    ticks = list(ticks_per_token)
    head = _head_length(primer, grammar.kind if grammar is not None else None)
    lead, music = primer[:head], primer[head:]
    after = _timeline(music, ticks)

    def prefill(window):
        seq = torch.tensor([h + [col[i] for col in window] for i, h in enumerate(heads)], device=device)
        logits, cache = model(seq, use_cache=True)
        return logits[:, -1].float(), cache, P + len(window)

    def window_from(start):
        """Window over music[start:] (start >= 1) from the next TimeShift on, moved further until it fits."""
        while True:
            while start < len(music) and ticks[music[start]] == 0:
                start += 1
            origin = after[start - 1]
            cols, segment = _layout([], music, after, start, origin, segment_ticks, controls, uncond_controls)
            if P + len(cols) < ctx or start >= len(music):
                return origin, cols, segment
            start += P + len(cols) - ctx + 1

    origin = 0
    cols, segment = _layout(lead, music, after, 0, 0, segment_ticks, controls, uncond_controls)
    if P + len(cols) > ctx:
        origin, cols, segment = window_from(max(1, len(music) - keep))
    logits, cache, length = prefill(cols)
    state = grammar.state_after(primer[-1]) if (grammar and primer) else START
    quiet = _silence_state(silence, primer)
    out = []
    elapsed = 0.0

    for _ in range(max_new_tokens):
        mixed = logits[1] + cfg_scale * (logits[0] - logits[1]) if use_cfg else logits[0]
        if grammar is not None:
            mixed = mixed.masked_fill(~grammar.allowed[state], float("-inf"))
        if silence is not None:
            mixed = mixed.masked_fill(silence.forbidden(quiet), float("-inf"))
        token = _sample(mixed, temperature, top_p, generator)
        if eos_id is not None and token == eos_id:
            break
        if seconds_per_token is not None and token < len(seconds_per_token):
            elapsed += seconds_per_token[token]
            if stop_seconds is not None and elapsed >= stop_seconds:
                break
        out.append(token)
        if grammar is not None:
            state = grammar.state_after(token)
        if silence is not None:
            silence.update(quiet, token)
        music.append(token)
        after.append((after[-1] if after else 0) + (ticks[token] if token < len(ticks) else 0))
        new = [(token, token)]
        j = (after[-1] - origin) // segment_ticks
        if j > segment:
            segment = j
            k = (origin + j * segment_ticks + segment_ticks // 2) // segment_ticks
            new += list(zip(controls(k), uncond_controls(k)))
        if length + len(new) > ctx:
            origin, cols, segment = window_from(max(1, len(music) - keep))
            logits, cache, length = prefill(cols)
            continue
        for tok_c, tok_u in new:
            step = torch.tensor([[tok_c], [tok_u]][: len(heads)], dtype=torch.long, device=device)
            logits, cache = model(step, cache=cache, use_cache=True)
            logits = logits[:, -1].float()
            length += 1
    return out

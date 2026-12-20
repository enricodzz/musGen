"""Evaluation sets: equal-length excerpts from the token cache and from a model.

Both kinds start in the middle of a piece at a TimeShift token (no BOS, no EOS) and have the
same number of tokens, so real and generated excerpts can be compared one to one. Most
training windows look like this as well.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..model.generate import generate_batch
from ..training.data import TIMESHIFT, WindowDataset


def reference_excerpts(ds: WindowDataset, n: int, length: int, seed: int = 0,
                       composer: int | None = None) -> tuple[list[np.ndarray], np.ndarray]:
    """``n`` random excerpts of ``length`` tokens from the pieces in ``ds`` and their composer classes.

    Excerpts start at a TimeShift token and stay inside one piece. With ``composer`` only pieces
    of that class are used. Returns empty results if no piece is long enough.
    """
    ends = ds.offsets[ds.owners + 1]
    ok = (ds.info.kind[ds.tokens[ds.starts]] == TIMESHIFT) & (ends - ds.starts >= length)
    if composer is not None:
        ok &= ds.composer_idx[ds.owners] == composer
    candidates = np.flatnonzero(ok)
    if len(candidates) == 0:
        return [], np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    pick = rng.choice(candidates, size=n, replace=len(candidates) < n)
    excerpts = [ds.tokens[s:s + length].astype(np.int64) for s in ds.starts[pick]]
    return excerpts, ds.composer_idx[ds.owners[pick]].astype(np.int64)


def model_excerpts(gen, n: int, length: int, condition: dict | None = None, batch_size: int = 64,
                   temperature: float = 1.0, top_p: float = 0.95, cfg_scale: float = 1.0,
                   seed: int = 0) -> list[np.ndarray]:
    """``n`` excerpts of ``length`` music tokens from a :class:`musgen.inference.Generator`.

    Like the reference excerpts they start without BOS, i.e. "somewhere in a piece". Models with
    segment conditions get their control tokens inserted; their excerpts can end a little early
    when the context is full.
    """
    cond = gen.spec.encode(condition)
    out: list[list[int]] = []
    for b, start in enumerate(range(0, n, batch_size)):
        out += generate_batch(gen.model, [cond] * min(batch_size, n - start), length, gen.grammar,
                              temperature=temperature, top_p=top_p, cfg_scale=cfg_scale,
                              uncond=gen.spec.any_prefix(), eos_id=gen.info.eos_id, seed=seed * 1000 + b,
                              **gen.control_kwargs(condition))
    return [np.array(x, dtype=np.int64) for x in out]


def write_midi(excerpts: list[np.ndarray], tokenizer, info, folder: str | Path, stem: str) -> Path:
    """Decode excerpts and save them as ``folder/stem_0000.mid`` … (e.g. for CLaMP 2 / FMD)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    special = {info.pad_id, info.bos_id, info.eos_id}
    for i, ids in enumerate(excerpts):
        music = [int(t) for t in ids if t < info.size and t not in special]
        tokenizer.decode([music]).dump_midi(str(folder / f"{stem}_{i:04d}.mid"))
    return folder

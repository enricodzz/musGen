"""Tokenize every split once and store compact arrays for training.

Layout of ``<out_dir>/<config name>/``::

    config.json          the tokenizer config used
    tokenizer.json       the MidiTok tokenizer (load with ``miditok.TSD(params=...)``)
    summary.json         token and note counts per split
    <split>/tokens.npy   all token ids of the split, concatenated (uint16)
    <split>/offsets.npy  piece i = tokens[offsets[i]:offsets[i + 1]] (int64)
    <split>/notes.npz    prepared notes in seconds + note_offsets (for features and augmentation)
    <split>/pieces.csv   one row per piece: metadata, n_tokens, n_notes

The whole MAESTRO train split is only a few tens of MB, so it fits into RAM in training.
Extra data (PianoCoRe) gets its own cache folder with the same layout and tokenizer, plus extra
piece columns such as ``source``.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..data.maestro import SPLITS
from ..data.midi import load_score, normalize_score, note_array, prepare_score
from ..parallel import default_workers
from .tokenizer import build_tokenizer, encode

_worker_cfg = None
_worker_tok = None
_worker_normalize = False

PIECE_COLUMNS = ["midi_filename", "canonical_composer", "canonical_title", "year", "duration"]


def _init_worker(cfg: dict, normalize: bool = False) -> None:
    global _worker_cfg, _worker_tok, _worker_normalize
    _worker_cfg, _worker_tok, _worker_normalize = cfg, build_tokenizer(cfg), normalize


def tokenize_file(path: str) -> tuple[np.ndarray, dict]:
    score = load_score(path)
    if _worker_normalize:
        score = normalize_score(score)
    prepared = prepare_score(score, _worker_cfg["sustain"])
    return np.asarray(encode(_worker_tok, prepared), dtype=np.uint16), note_array(prepared)


def tokenize_file_or_error(path: str):
    """Like :func:`tokenize_file`, but returns the error message instead of raising."""
    try:
        return tokenize_file(path)
    except Exception as e:  # noqa: BLE001 - a broken file must not stop the whole cache
        return f"{type(e).__name__}: {e}"


def _run(paths, cfg, workers, desc, normalize=False, skip_errors=False):
    fn = tokenize_file_or_error if skip_errors else tokenize_file
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg, normalize)) as ex:
            return list(tqdm(ex.map(fn, paths, chunksize=4), total=len(paths), desc=desc))
    _init_worker(cfg, normalize)
    return [fn(p) for p in tqdm(paths, desc=desc)]


def build_cache(df: pd.DataFrame, cfg: dict, out_dir: str | Path, workers: int | None = None,
                splits=SPLITS, name: str | None = None, columns=PIECE_COLUMNS,
                normalize: bool = False, skip_errors: bool = False) -> dict:
    """Tokenize the pieces of ``df`` (metadata with ``split`` and ``path`` columns) per split.

    ``name``: cache folder (default: the tokenizer config's name). ``columns``: piece columns to
    keep. ``normalize``: bring every file to one track at 120 BPM first (for data that is not
    MAESTRO). ``skip_errors``: leave out files that fail and list them in ``failed_<split>.csv``.
    """
    out = Path(out_dir) / (name or cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(cfg)
    if len(tokenizer) > np.iinfo(np.uint16).max:
        raise ValueError("vocabulary too large for uint16 token ids")
    tokenizer.save(out)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    workers = workers or default_workers()

    summary = {"config": cfg["name"], "vocab_size": len(tokenizer), "splits": {}}
    if name:
        summary["name"] = name
    for split in splits:
        part = df[df["split"] == split].reset_index(drop=True)
        results = _run(list(part["path"]), cfg, workers, desc=f"Tokenize {split}",
                       normalize=normalize, skip_errors=skip_errors)
        failed = [i for i, r in enumerate(results) if isinstance(r, str)]
        if failed:
            pd.DataFrame({"path": part.loc[failed, "path"], "error": [results[i] for i in failed]}).to_csv(
                out / f"failed_{split}.csv", index=False)
            keep = sorted(set(range(len(results))) - set(failed))
            part, results = part.loc[keep].reset_index(drop=True), [results[i] for i in keep]
        lengths = np.array([len(ids) for ids, _ in results], dtype=np.int64)
        note_counts = np.array([len(n["onset"]) for _, n in results], dtype=np.int64)

        d = out / split
        d.mkdir(exist_ok=True)
        np.save(d / "tokens.npy", np.concatenate([ids for ids, _ in results]))
        np.save(d / "offsets.npy", np.concatenate([[0], np.cumsum(lengths)]))
        np.savez_compressed(
            d / "notes.npz",
            onset=np.concatenate([n["onset"] for _, n in results]).astype(np.float32),
            duration=np.concatenate([n["duration"] for _, n in results]).astype(np.float32),
            pitch=np.concatenate([n["pitch"] for _, n in results]).astype(np.uint8),
            velocity=np.concatenate([n["velocity"] for _, n in results]).astype(np.uint8),
            note_offsets=np.concatenate([[0], np.cumsum(note_counts)]),
        )
        pieces = part[list(columns)].copy()
        pieces["n_tokens"], pieces["n_notes"] = lengths, note_counts
        pieces.to_csv(d / "pieces.csv", index=False)

        seconds = float(part["duration"].sum())
        summary["splits"][split] = {
            "pieces": len(part),
            "hours": round(seconds / 3600, 1),
            "tokens": int(lengths.sum()),
            "notes": int(note_counts.sum()),
            "tokens_per_s": round(float(lengths.sum()) / seconds, 1),
        }
        if failed:
            summary["splits"][split]["failed"] = len(failed)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_split(cache_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """(tokens, offsets, pieces) of one split from a cache directory."""
    d = Path(cache_dir) / split
    return np.load(d / "tokens.npy"), np.load(d / "offsets.npy"), pd.read_csv(d / "pieces.csv")

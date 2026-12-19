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
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..data.maestro import SPLITS
from ..data.midi import load_score, note_array, prepare_score
from ..parallel import default_workers
from .tokenizer import build_tokenizer, encode

_worker_cfg = None
_worker_tok = None

PIECE_COLUMNS = ["midi_filename", "canonical_composer", "canonical_title", "year", "duration"]


def _init_worker(cfg: dict) -> None:
    global _worker_cfg, _worker_tok
    _worker_cfg, _worker_tok = cfg, build_tokenizer(cfg)


def tokenize_file(path: str) -> tuple[np.ndarray, dict]:
    prepared = prepare_score(load_score(path), _worker_cfg["sustain"])
    return np.asarray(encode(_worker_tok, prepared), dtype=np.uint16), note_array(prepared)


def _run(paths, cfg, workers, desc):
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg,)) as ex:
            return list(tqdm(ex.map(tokenize_file, paths, chunksize=4), total=len(paths), desc=desc))
    _init_worker(cfg)
    return [tokenize_file(p) for p in tqdm(paths, desc=desc)]


def build_cache(df: pd.DataFrame, cfg: dict, out_dir: str | Path, workers: int | None = None,
                splits=SPLITS) -> dict:
    """Tokenize the pieces of ``df`` (MAESTRO metadata with a ``path`` column) per split."""
    out = Path(out_dir) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(cfg)
    if len(tokenizer) > np.iinfo(np.uint16).max:
        raise ValueError("vocabulary too large for uint16 token ids")
    tokenizer.save(out)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    workers = workers or default_workers()

    summary = {"config": cfg["name"], "vocab_size": len(tokenizer), "splits": {}}
    for split in splits:
        part = df[df["split"] == split].reset_index(drop=True)
        results = _run(list(part["path"]), cfg, workers, desc=f"Tokenize {split}")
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
        pieces = part[PIECE_COLUMNS].copy()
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
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_split(cache_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """(tokens, offsets, pieces) of one split from a cache directory."""
    d = Path(cache_dir) / split
    return np.load(d / "tokens.npy"), np.load(d / "offsets.npy"), pd.read_csv(d / "pieces.csv")

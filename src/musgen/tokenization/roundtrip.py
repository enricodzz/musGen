"""MIDI -> tokens -> MIDI: how much does the tokenization lose?

The reference is the prepared score (e.g. sustain baked in), i.e. exactly what the tokenizer
sees. Notes are matched per pitch by onset (default tolerance 50 ms).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..data.midi import load_score, note_array, prepare_score
from ..parallel import default_workers
from .tokenizer import build_tokenizer, decode, encode, max_duration_s

ONSET_TOL_S = 0.05

_worker_cfg = None
_worker_tok = None


def match_notes(ref_onset, ref_pitch, est_onset, est_pitch, tol: float = ONSET_TOL_S):
    """Greedy one-to-one matching of notes with the same pitch whose onsets differ <= tol.

    Returns index arrays (into ref, into est) of the matched pairs.
    """
    ref_idx, est_idx = [], []
    for pitch in np.intersect1d(ref_pitch, est_pitch):
        r = np.flatnonzero(ref_pitch == pitch)
        e = np.flatnonzero(est_pitch == pitch)
        r = r[np.argsort(ref_onset[r], kind="stable")]
        e = e[np.argsort(est_onset[e], kind="stable")]
        i = j = 0
        while i < len(r) and j < len(e):
            diff = est_onset[e[j]] - ref_onset[r[i]]
            if abs(diff) <= tol:
                ref_idx.append(r[i])
                est_idx.append(e[j])
                i += 1
                j += 1
            elif diff < 0:
                j += 1
            else:
                i += 1
    return np.asarray(ref_idx, dtype=int), np.asarray(est_idx, dtype=int)


def compare(ref: dict, est: dict, max_dur: float, tol: float = ONSET_TOL_S) -> dict:
    """Round-trip metrics between two note arrays (see ``note_array``)."""
    ri, ei = match_notes(ref["onset"], ref["pitch"], est["onset"], est["pitch"], tol)
    onset_err = np.abs(est["onset"][ei] - ref["onset"][ri]) * 1000
    expected_dur = np.minimum(ref["duration"][ri], max_dur)  # clipping at max_dur is by design
    dur_err = np.abs(est["duration"][ei] - expected_dur) * 1000
    vel_err = np.abs(est["velocity"][ei].astype(int) - ref["velocity"][ri].astype(int))
    pct = lambda x, q: float(np.percentile(x, q)) if len(x) else float("nan")  # noqa: E731
    return {
        "n_ref": len(ref["onset"]),
        "n_est": len(est["onset"]),
        "recall": len(ri) / max(1, len(ref["onset"])),
        "precision": len(ei) / max(1, len(est["onset"])),
        "onset_err_ms_mean": float(onset_err.mean()) if len(ri) else float("nan"),
        "onset_err_ms_p95": pct(onset_err, 95),
        "onset_err_ms_max": float(onset_err.max()) if len(ri) else float("nan"),
        "dur_err_ms_median": pct(dur_err, 50),
        "dur_err_ms_p95": pct(dur_err, 95),
        "dur_clipped_share": float((ref["duration"] > max_dur).mean()) if len(ref["onset"]) else 0.0,
        "vel_err_mean": float(vel_err.mean()) if len(ri) else float("nan"),
    }


def _init_worker(cfg: dict) -> None:
    global _worker_cfg, _worker_tok
    _worker_cfg, _worker_tok = cfg, build_tokenizer(cfg)


def roundtrip_file(path: str) -> dict:
    """Prepare, encode, decode and compare one file (uses the worker's tokenizer)."""
    prepared = prepare_score(load_score(path), _worker_cfg["sustain"])
    ids = encode(_worker_tok, prepared)
    ref, est = note_array(prepared), note_array(decode(_worker_tok, ids))
    duration = float(prepared.to("second").end())
    row = {"path": str(path), "duration_s": duration, "n_tokens": len(ids), "tokens_per_s": len(ids) / duration}
    row.update(compare(ref, est, max_duration_s(_worker_tok)))
    return row


def roundtrip_dataset(paths, cfg: dict, workers: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Round trip for many files. Returns (one row per file, summary)."""
    paths = [str(p) for p in paths]
    workers = workers or default_workers()
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg,)) as ex:
            rows = list(tqdm(ex.map(roundtrip_file, paths, chunksize=4), total=len(paths), desc="Round trip"))
    else:
        _init_worker(cfg)
        rows = [roundtrip_file(p) for p in tqdm(paths, desc="Round trip")]
    df = pd.DataFrame(rows)
    total_s = df["duration_s"].sum()
    summary = {
        "files": len(df),
        "hours": round(total_s / 3600, 1),
        "notes_ref": int(df["n_ref"].sum()),
        "notes_decoded": int(df["n_est"].sum()),
        "recall": round(float((df["recall"] * df["n_ref"]).sum() / df["n_ref"].sum()), 5),
        "precision": round(float((df["precision"] * df["n_est"]).sum() / df["n_est"].sum()), 5),
        "onset_err_ms_mean": round(float(df["onset_err_ms_mean"].mean()), 2),
        "onset_err_ms_p95": round(float(df["onset_err_ms_p95"].median()), 2),
        "onset_err_ms_max": round(float(df["onset_err_ms_max"].max()), 2),
        "dur_err_ms_median": round(float(df["dur_err_ms_median"].median()), 2),
        "dur_clipped_share": round(float((df["dur_clipped_share"] * df["n_ref"]).sum() / df["n_ref"].sum()), 4),
        "vel_err_mean": round(float(df["vel_err_mean"].mean()), 2),
        "tokens": int(df["n_tokens"].sum()),
        "tokens_per_s": round(float(df["n_tokens"].sum() / total_s), 1),
        "seconds_per_1024_tokens": round(float(1024 * total_s / df["n_tokens"].sum()), 1),
    }
    return df, summary

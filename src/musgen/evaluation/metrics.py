"""Numbers to compare models.

- ``loss_by_kind``: validation loss split by the type of the predicted token. Shows where a model
  struggles (timing, pitch, loudness, note length) and what the conditions help with.
- ``excerpt_features`` / ``compare_features``: simple note statistics of real and generated
  excerpts and how well their distributions overlap (1 = identical, 0 = disjoint).
- ``frechet_distance``: distance between two sets of embeddings, as in FID / FMD.
- ``fidelity``: does a model hit the requested density / dynamics level?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..training.data import DURATION, IGNORE, PITCH, TIMESHIFT, VELOCITY, BatchMaker, TokenInfo, segment_features
from .sets import model_excerpts

KIND_NAMES = {TIMESHIFT: "TimeShift", PITCH: "Pitch", VELOCITY: "Velocity", DURATION: "Duration"}

FEATURES = {
    "density": "Noten pro Sekunde",
    "velocity_mean": "Velocity (Mittel)",
    "velocity_std": "Velocity (Streuung)",
    "pitch_mean": "Tonhöhe (Mittel)",
    "pitch_range": "Tonumfang (Halbtöne)",
    "pitch_class_entropy": "Tonklassen-Entropie (Bit)",
    "interval_mean": "Tonschritt (Halbtöne)",
    "polyphony": "Gleichzeitig klingende Töne",
    "ioi_mean": "Abstand der Anschläge (s)",
    "chord_share": "Anteil Akkord-Anschläge",
    "duration_median": "Notendauer (Median, s)",
    "pause_max": "Längste Pause (s)",
}


# ---- loss per token type ---------------------------------------------------------------------
@torch.no_grad()
def loss_by_kind(model, maker: BatchMaker, n_windows: int = 256, batch_size: int = 16,
                 conditioned: bool = True, seed: int = 0) -> dict[str, float]:
    """Mean cross-entropy per type of the target token on un-augmented windows of ``maker``.

    ``conditioned=False`` uses the ANY prefix. ``gesamt`` is the mean over all targets, like the
    validation loss during training.
    """
    model.eval()
    device = next(model.parameters()).device
    info = maker.info
    rng = np.random.default_rng(seed)
    sums, counts = np.zeros(5), np.zeros(5)
    for start in range(0, n_windows, batch_size):
        x, y = maker.make(min(batch_size, n_windows - start), rng, train=False, conditioned=conditioned)
        logits, _ = model(torch.from_numpy(x).to(device))
        flat = y.reshape(-1)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), torch.from_numpy(flat).to(device),
                               ignore_index=IGNORE, reduction="none").cpu().numpy()
        valid = flat != IGNORE
        kinds = info.kind[np.clip(flat[valid], 0, info.size - 1)].astype(np.int64)
        np.add.at(sums, kinds, loss[valid])
        np.add.at(counts, kinds, 1)
    result = {name: float(sums[k] / counts[k]) for k, name in KIND_NAMES.items() if counts[k]}
    result["gesamt"] = float(sums.sum() / counts.sum())
    return result


# ---- note statistics ---------------------------------------------------------------------------
def note_arrays(ids, info: TokenInfo):
    """(onset s, pitch, velocity, duration s) of the complete notes in a token sequence."""
    ids = np.asarray(ids, dtype=np.int64)
    ids = ids[ids < info.size]
    kind = info.kind[ids]
    ticks = np.cumsum(np.where(kind == TIMESHIFT, info.ticks[ids], 0))
    p = np.flatnonzero(kind == PITCH)
    p = p[p + 2 < len(ids)]
    p = p[(kind[p + 1] == VELOCITY) & (kind[p + 2] == DURATION)]
    return ticks[p], info.pitch[ids[p]], info.velocity[ids[p + 1]], info.ticks[ids[p + 2]]


def silences(onset_ticks: np.ndarray, duration_ticks: np.ndarray) -> np.ndarray:
    """Lengths in ticks of the stretches with no note sounding between the first onset and the
    end of the last note (durations include the sustain pedal)."""
    if len(onset_ticks) < 2:
        return np.zeros(0, np.int64)
    order = np.argsort(onset_ticks, kind="stable")
    on = onset_ticks[order]
    end = np.maximum.accumulate((onset_ticks + duration_ticks)[order])
    gaps = on[1:] - end[:-1]
    return gaps[gaps > 0]


def lead_in(ids, info: TokenInfo) -> float:
    """Seconds before the first note (time shifts at the start of a sequence)."""
    onset_ticks = note_arrays(ids, info)[0]
    return float(onset_ticks[0] * info.sec_per_tick) if len(onset_ticks) else float("nan")


def excerpt_features(ids, info: TokenInfo) -> dict[str, float]:
    """Note statistics of one excerpt (NaN if it has fewer than two notes)."""
    onset_ticks, pitch, velocity, duration_ticks = note_arrays(ids, info)
    n = len(onset_ticks)
    if n < 2:
        return {name: float("nan") for name in FEATURES}
    sec = info.sec_per_tick
    onsets, counts = np.unique(onset_ticks, return_counts=True)
    ends = np.sort(onset_ticks + duration_ticks)
    sounding = np.searchsorted(np.sort(onset_ticks), onsets, side="right") - np.searchsorted(ends, onsets, side="right")
    classes = np.bincount(pitch % 12, minlength=12) / n
    classes = classes[classes > 0]
    order = np.lexsort((pitch, onset_ticks))
    gaps = silences(onset_ticks, duration_ticks)
    return {
        "density": n / max((onset_ticks[-1] - onset_ticks[0]) * sec, 1.0),
        "velocity_mean": float(velocity.mean()),
        "velocity_std": float(velocity.std()),
        "pitch_mean": float(pitch.mean()),
        "pitch_range": float(pitch.max() - pitch.min()),
        "pitch_class_entropy": float(-(classes * np.log2(classes)).sum()),
        "interval_mean": float(np.abs(np.diff(pitch[order])).mean()),
        "polyphony": float(sounding.mean()),
        "ioi_mean": float(np.diff(onsets).mean() * sec) if len(onsets) > 1 else float("nan"),
        "chord_share": float((counts > 1).mean()),
        "duration_median": float(np.median(duration_ticks) * sec),
        "pause_max": float(gaps.max() * sec) if len(gaps) else 0.0,
    }


def feature_table(excerpts, info: TokenInfo) -> pd.DataFrame:
    return pd.DataFrame([excerpt_features(ids, info) for ids in excerpts], columns=list(FEATURES))


def overlap_and_kld(a, b, points: int = 512) -> tuple[float, float]:
    """Overlapping area (1 = identical, 0 = disjoint) and KL(a || b) of two Gaussian KDEs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    pooled = np.concatenate([a, b])
    std = pooled.std()
    if std == 0:
        return 1.0, 0.0
    h = 1.06 * std * len(pooled) ** (-1 / 5)  # Silverman's rule on the pooled data
    grid = np.linspace(pooled.min() - 3 * h, pooled.max() + 3 * h, points)

    def density(x):
        d = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2).sum(axis=1)
        return d / d.sum()

    p, q = density(a), density(b)
    eps = 1e-12
    return float(np.minimum(p, q).sum()), float((p * np.log((p + eps) / (q + eps))).sum())


def compare_features(reference: pd.DataFrame, generated: pd.DataFrame) -> pd.DataFrame:
    """Per feature: mean of real and generated excerpts, overlap and KLD of the distributions."""
    rows = []
    for name, label in FEATURES.items():
        a, b = reference[name].dropna().to_numpy(), generated[name].dropna().to_numpy()
        overlap, kld = overlap_and_kld(a, b)
        rows.append({"Merkmal": label, "echt": float(a.mean()) if len(a) else float("nan"),
                     "erzeugt": float(b.mean()) if len(b) else float("nan"), "Überlappung": overlap, "KLD": kld})
    return pd.DataFrame(rows)


# ---- embeddings ----------------------------------------------------------------------------------
def frechet_distance(a: np.ndarray, b: np.ndarray, shrinkage: float = 0.0) -> float:
    """Fréchet distance between Gaussians fitted to two embedding sets (rows = samples).

    ``shrinkage`` (0..1) pulls the covariances towards a scaled identity, which stabilises small
    sets. Compare models only with the same set sizes: the value depends on them.
    """
    def fit(x):
        x = np.asarray(x, dtype=np.float64)
        cov = np.cov(x, rowvar=False)
        if shrinkage:
            cov = (1 - shrinkage) * cov + shrinkage * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        return x.mean(axis=0), cov

    (m1, c1), (m2, c2) = fit(a), fit(b)
    w, v = np.linalg.eigh(c1)
    root = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    cross = np.sqrt(np.clip(np.linalg.eigvalsh(root @ c2 @ root), 0, None)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * cross)


# ---- conditions -------------------------------------------------------------------------------------
def fidelity(gen, attribute: str, n_per_level: int, length: int, cfg_scale: float = 1.5,
             batch_size: int = 64, temperature: float = 1.0, top_p: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """Requested vs. measured level of ``attribute`` ("density" or "dynamics") for every level.

    Use ``length`` = model context minus prefix: window-layout levels were measured on windows of
    that size. Segment-layout models get the level for every segment and are measured per
    complete segment (one row per segment).
    """
    if attribute not in ("density", "dynamics"):
        raise ValueError("attribute must be 'density' or 'dynamics'")
    n_levels = gen.spec.n_density if attribute == "density" else gen.spec.n_dynamics
    key = "density" if attribute == "density" else "velocity"
    to_level = gen.spec.density_level if attribute == "density" else gen.spec.dynamics_level
    rows = []
    for level in range(n_levels):
        excerpts = model_excerpts(gen, n_per_level, length, {attribute: level}, batch_size=batch_size,
                                  temperature=temperature, top_p=top_p, cfg_scale=cfg_scale, seed=seed + level)
        for ids in excerpts:
            if gen.spec.segmented:
                f = segment_features(ids, gen.info, gen.spec.segment_s)
                full = f["span"] >= gen.spec.segment_s - 1e-9
                values = [v for v in f[key][full] if np.isfinite(v)]
            else:
                _, density, velocity = gen.info.features(ids)
                values = [density if attribute == "density" else velocity]
            for value in values:
                rows.append({"Merkmal": attribute, "angefordert": level, "gemessen": to_level(value)})
    return pd.DataFrame(rows)

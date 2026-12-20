"""Training data from the token cache: random windows, token-level augmentation, condition labels.

A training sequence is ``prefix + music window`` with ``len(sequence) = context + 1``
(inputs = seq[:-1], targets = seq[1:]). Windows start at a TimeShift token (or at the piece start,
then with BOS) and may run into the end of the piece (then EOS and padding). Augmentation maps
token ids through lookup tables, so it costs almost nothing; condition labels are measured on the
augmented window, so they always fit.

In the segment layout (``spec.segment_s``) two control tokens (density, dynamics) open every
segment of the window, see :mod:`.conditions`; the end of the window that no longer fits is cut
off. Condition and control tokens are never prediction targets. Several caches (MAESTRO,
PianoCoRe) can be mixed with weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.maestro import OTHER, SPLITS, composer_classes, composer_slug
from ..tokenization.cache import load_split
from .conditions import ConditionSpec, composer_list

IGNORE = -100
PIANO_RANGE = (21, 108)
TIMESHIFT, PITCH, VELOCITY, DURATION = 1, 2, 3, 4
SOURCE_COLUMN = "source"
MAESTRO_SOURCE = "MAESTRO"  # caches without a source column hold MAESTRO performances


class TokenInfo:
    """Lookup tables over a MidiTok TSD vocabulary. MAESTRO: 120 BPM, so one beat is 0.5 s."""

    def __init__(self, vocab: dict[str, int], bpm: float = 120.0):
        self.size = max(vocab.values()) + 1
        self.pad_id, self.bos_id, self.eos_id = vocab["PAD_None"], vocab["BOS_None"], vocab["EOS_None"]
        self.kind = np.zeros(self.size, np.int8)
        self.ticks = np.zeros(self.size, np.int64)
        self.pitch = np.full(self.size, -1, np.int64)
        self.velocity = np.full(self.size, -1, np.int64)
        parsed = [(name.split("_", 1), idx) for name, idx in vocab.items()]
        resolutions = [int(v.split(".")[2]) for (t, v), _ in parsed if t in ("TimeShift", "Duration")]
        self.res = max(resolutions)
        self.sec_per_tick = 60.0 / bpm / self.res
        for (typ, value), idx in parsed:
            if typ in ("TimeShift", "Duration"):
                beats, pos, res = (int(x) for x in value.split("."))
                self.kind[idx] = TIMESHIFT if typ == "TimeShift" else DURATION
                self.ticks[idx] = beats * self.res + pos * (self.res // res)
            elif typ == "Pitch":
                self.kind[idx], self.pitch[idx] = PITCH, int(value)
            elif typ == "Velocity":
                self.kind[idx], self.velocity[idx] = VELOCITY, int(value)
        self.pitch_id = {int(self.pitch[i]): i for i in np.flatnonzero(self.kind == PITCH)}
        self.velocity_ids = np.flatnonzero(self.kind == VELOCITY)[np.argsort(self.velocity[self.kind == VELOCITY])]
        self.timeshift_ticks = np.where(self.kind == TIMESHIFT, self.ticks, 0)

    def segment_ticks(self, segment_s: float) -> int:
        """Length of a segment in ticks (time is counted in integer ticks, so boundaries are exact)."""
        return int(round(segment_s / self.sec_per_tick))

    # ---- augmentation lookup tables (identity for all other tokens) ------------------------
    def transpose_lut(self, semitones: int) -> np.ndarray:
        lut = np.arange(self.size)
        for pitch, idx in self.pitch_id.items():
            if pitch + semitones in self.pitch_id:
                lut[idx] = self.pitch_id[pitch + semitones]
        return lut

    def velocity_lut(self, bins: int) -> np.ndarray:
        lut = np.arange(self.size)
        n = len(self.velocity_ids)
        for i, idx in enumerate(self.velocity_ids):
            lut[idx] = self.velocity_ids[min(max(i + bins, 0), n - 1)]
        return lut

    def stretch_lut(self, factor: float) -> np.ndarray:
        """Scale TimeShift and Duration values by ``factor`` (nearest representable value)."""
        lut = np.arange(self.size)
        for kind in (TIMESHIFT, DURATION):
            ids = np.flatnonzero(self.kind == kind)
            ids = ids[np.argsort(self.ticks[ids])]
            values = self.ticks[ids]
            target = np.maximum(np.rint(values * factor), values.min())
            pos = np.clip(np.searchsorted(values, target), 1, len(values) - 1)
            nearer_left = (target - values[pos - 1]) <= (values[pos] - target)
            lut[ids] = ids[np.where(nearer_left, pos - 1, pos)]
        return lut

    # ---- measurements ----------------------------------------------------------------------
    def features(self, ids: np.ndarray) -> tuple[int, float, float]:
        """(notes, notes per second between first and last onset, mean velocity) of a window."""
        kind = self.kind[ids]
        time = np.cumsum(np.where(kind == TIMESHIFT, self.ticks[ids], 0)) * self.sec_per_tick
        onsets = time[kind == PITCH]
        velocities = self.velocity[ids][kind == VELOCITY]
        n = len(onsets)
        density = n / max(float(onsets[-1] - onsets[0]), 1.0) if n >= 2 else float("nan")
        mean_velocity = float(velocities.mean()) if len(velocities) else float("nan")
        return n, density, mean_velocity


def segment_features(ids, info: TokenInfo, segment_s: float) -> dict[str, np.ndarray]:
    """Measurements per segment of ``segment_s`` seconds, counted from the start of ``ids``.

    ``density``: notes per second of the observed part, ``velocity``: mean velocity (NaN without
    notes), ``span``: observed seconds (only the last segment is cut short by the end of ``ids``),
    ``starts``: index of the TimeShift token that enters each later segment, ``segment``: the
    segment it enters. Tokens that are not music (BOS, condition tokens) take no time.
    """
    ids = np.asarray(ids, dtype=np.int64)
    music = ids < info.size
    kind = np.where(music, info.kind[np.where(music, ids, 0)], 0)
    ticks = np.cumsum(np.where(kind == TIMESHIFT, info.ticks[np.where(music, ids, 0)], 0))
    seg_ticks = info.segment_ticks(segment_s)
    seg = ticks // seg_ticks
    n = int(seg[-1]) + 1 if len(ids) else 1
    notes, vel = kind == PITCH, kind == VELOCITY
    count = np.bincount(seg[notes], minlength=n).astype(np.float64)
    vel_sum = np.bincount(seg[vel], weights=info.velocity[ids[vel]].astype(np.float64), minlength=n)
    vel_n = np.bincount(seg[vel], minlength=n)
    end = int(ticks[-1]) if len(ids) else 0
    k = np.arange(n)
    span = (np.minimum((k + 1) * seg_ticks, end) - k * seg_ticks) * info.sec_per_tick
    density = np.divide(count, span, out=np.full(n, np.nan), where=span > 0)
    velocity = np.divide(vel_sum, vel_n, out=np.full(n, np.nan), where=vel_n > 0)
    starts = np.flatnonzero(np.diff(seg, prepend=0) > 0)
    return {"density": density, "velocity": velocity, "span": span, "starts": starts, "segment": seg[starts]}


def insert_controls(ids, starts, segments, controls, bos_id: int) -> np.ndarray:
    """``ids`` with ``controls[k]`` (token ids) opening every segment ``k``.

    Segment 0 opens before the first music token (after a leading BOS); a later segment opens
    right after the TimeShift at ``starts[i]`` that enters segment ``segments[i]``.
    """
    ids = np.asarray(ids, dtype=np.int64)
    head = 1 if len(ids) and ids[0] == bos_id else 0
    parts, prev = [ids[:head], np.asarray(controls[0], dtype=np.int64)], head
    for pos, k in zip(starts, segments):
        parts += [ids[prev:pos + 1], np.asarray(controls[int(k)], dtype=np.int64)]
        prev = pos + 1
    parts.append(ids[prev:])
    return np.concatenate(parts)


class WindowDataset:
    """All valid window starts of one split (uniform over starts = weighted by piece length)."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray, composer_idx: np.ndarray,
                 info: TokenInfo, music_len: int, source_idx: np.ndarray | None = None):
        self.tokens, self.offsets, self.composer_idx = tokens, offsets, composer_idx
        self.source_idx = source_idx
        self.info, self.music_len = info, music_len
        starts, owners = [], []
        for p in range(len(offsets) - 1):
            a, b = int(offsets[p]), int(offsets[p + 1])
            ts = np.flatnonzero(info.kind[tokens[a:b]] == TIMESHIFT) + a
            ts = ts[(b - ts) >= music_len // 2]  # at least half a window of music left
            s = np.union1d([a], ts)
            starts.append(s)
            owners.append(np.full(len(s), p, np.int32))
        self.starts = np.concatenate(starts)
        self.owners = np.concatenate(owners)

    def __len__(self) -> int:
        return len(self.starts)

    def window(self, k: int) -> tuple[np.ndarray, int]:
        s, p = int(self.starts[k]), int(self.owners[k])
        a, b = int(self.offsets[p]), int(self.offsets[p + 1])
        room = self.music_len
        parts = []
        if s == a:
            parts.append(np.array([self.info.bos_id]))
            room -= 1
        seg = self.tokens[s:min(s + room, b)].astype(np.int64)
        parts.append(seg)
        if s + len(seg) >= b and len(seg) < room:
            parts.append(np.array([self.info.eos_id]))
        return np.concatenate(parts), p


class BatchMaker:
    """Training or evaluation batches from one window dataset or several (mixed by ``weights``)."""

    def __init__(self, dataset: WindowDataset | list[WindowDataset], spec: ConditionSpec, context: int,
                 augment: dict | None = None, cond_dropout: dict | None = None, weights=None):
        self.datasets = list(dataset) if isinstance(dataset, (list, tuple)) else [dataset]
        self.ds = self.datasets[0]
        w = np.asarray(weights if weights is not None else [1.0] * len(self.datasets), dtype=np.float64)
        if len(w) != len(self.datasets) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("need one non-negative weight per dataset")
        self.weights = w / w.sum()
        self.spec, self.info = spec, self.ds.info
        self.P = spec.prefix_len
        self.seq_len = context + 1
        if any(d.music_len != self.seq_len - self.P for d in self.datasets):
            raise ValueError("dataset.music_len must be context + 1 - prefix_len")
        augment = augment or {}
        self.transpose = int(augment.get("transpose", 0))
        self.t_luts = np.stack([self.info.transpose_lut(s) for s in range(-self.transpose, self.transpose + 1)])
        v = int(augment.get("velocity_shift", 0))
        self.v_luts = np.stack([self.info.velocity_lut(s) for s in range(-v, v + 1)])
        self.s_luts = np.stack([self.info.stretch_lut(f) for f in augment.get("stretch", [1.0])])
        cond_dropout = cond_dropout or {}
        self.p_all = float(cond_dropout.get("all", 0.0))
        self.p_each = float(cond_dropout.get("each", 0.0))
        self.p_segment = float(cond_dropout.get("segment", 0.0))
        self.p_source = float(cond_dropout.get("source", 0.0))

    def _augment(self, music: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        music = self.s_luts[rng.integers(len(self.s_luts))][music]
        music = self.v_luts[rng.integers(len(self.v_luts))][music]
        pitches = self.info.pitch[music]
        pitches = pitches[pitches >= 0]
        if self.transpose and len(pitches):
            lo = max(-self.transpose, PIANO_RANGE[0] - int(pitches.min()))
            hi = min(self.transpose, PIANO_RANGE[1] - int(pitches.max()))
            if lo <= hi:
                music = self.t_luts[rng.integers(lo, hi + 1) + self.transpose][music]
        return music

    def labels(self, music: np.ndarray, piece: int, ds: WindowDataset | None = None) -> dict:
        """Condition labels measured on ``music``: composer, source and density/dynamics.

        In the segment layout density and dynamics are lists with one level per segment (None for
        a last segment that covers less than half a segment, or without notes for dynamics).
        """
        ds = ds or self.ds
        composer = int(ds.composer_idx[piece])
        out = {"composer": composer if composer >= 0 else None}
        if self.spec.sources:
            source = int(ds.source_idx[piece]) if ds.source_idx is not None else -1
            out["source"] = source if source >= 0 else None
        if self.spec.segmented:
            f = segment_features(music, self.info, self.spec.segment_s)
            enough = f["span"] >= self.spec.segment_s / 2
            out["density"] = [self.spec.density_level(d) if ok and np.isfinite(d) else None
                              for d, ok in zip(f["density"], enough)]
            out["dynamics"] = [self.spec.dynamics_level(v) if ok and np.isfinite(v) else None
                               for v, ok in zip(f["velocity"], enough)]
            out["_starts"], out["_segments"] = f["starts"], f["segment"]
        else:
            n, density, velocity = self.info.features(music)
            out["density"] = self.spec.density_level(density) if n >= 2 else None
            out["dynamics"] = self.spec.dynamics_level(velocity) if n >= 1 else None
        return out

    def _unconditioned(self, labels: dict) -> dict:
        """Composer, density and dynamics ANY; the source stays (as in the CFG branch)."""
        out = dict(labels, composer=None)
        for a in ("density", "dynamics"):
            out[a] = [None] * len(labels[a]) if self.spec.segmented else None
        return out

    def _drop(self, labels: dict, rng: np.random.Generator) -> dict:
        if rng.random() < self.p_all:
            labels = self._unconditioned(labels)
        else:
            labels = dict(labels)
            for a in ("composer", "density", "dynamics"):
                if rng.random() < self.p_each:
                    labels[a] = [None] * len(labels[a]) if self.spec.segmented and a != "composer" else None
            if self.spec.segmented and self.p_segment > 0:
                for a in ("density", "dynamics"):
                    labels[a] = [None if rng.random() < self.p_segment else v for v in labels[a]]
        if "source" in labels and self.p_source > 0 and rng.random() < self.p_source:
            labels = dict(labels, source=None)
        return labels

    def sequence(self, labels: dict, music: np.ndarray) -> np.ndarray:
        """Prefix plus music, with the control tokens in the segment layout (at most context + 1)."""
        prefix = np.array(self.spec.prefix_ids(**{a: labels.get(a) for a in self.spec.prefix_attributes}),
                          dtype=np.int64)
        if not self.spec.segmented:
            return np.concatenate([prefix, music])
        controls = [self.spec.control_ids(d, y) for d, y in zip(labels["density"], labels["dynamics"])]
        body = insert_controls(music, labels["_starts"], labels["_segments"], controls, self.info.bos_id)
        return np.concatenate([prefix, body])[: self.seq_len]

    def make(self, batch_size: int, rng: np.random.Generator, train: bool = True, conditioned: bool = True):
        """Inputs and targets, both (batch_size, context). ``train`` enables augmentation and dropout."""
        seqs = np.full((batch_size, self.seq_len), self.info.pad_id, np.int64)
        for i in range(batch_size):
            ds = self.datasets[rng.choice(len(self.datasets), p=self.weights)] if len(self.datasets) > 1 else self.ds
            music, piece = ds.window(int(rng.integers(len(ds))))
            if train:
                music = self._augment(music, rng)
            labels = self.labels(music, piece, ds)
            if not conditioned:
                labels = self._unconditioned(labels)
            if train:
                labels = self._drop(labels, rng)
            seq = self.sequence(labels, music)
            seqs[i, :len(seq)] = seq
        x, y = seqs[:, :-1], seqs[:, 1:].copy()
        y[:, : self.P - 1] = IGNORE
        y[(y == self.info.pad_id) | (y == self.info.bos_id) | (y >= self.info.size)] = IGNORE
        return x, y


# ---- assembling everything from a cache directory -----------------------------------------
def piece_table(cache_dir) -> pd.DataFrame:
    """Piece metadata of all splits (without loading the token arrays)."""
    frames = [pd.read_csv(Path(cache_dir) / split / "pieces.csv").assign(split=split) for split in SPLITS]
    return pd.concat(frames, ignore_index=True)


def fit_edges(values: np.ndarray, n_bins: int) -> list[float]:
    values = values[np.isfinite(values)]
    return [float(q) for q in np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])]


def build_spec(cache_dir, info: TokenInfo, context: int, n_bins: int = 5, top_k: int = 12,
               n_samples: int = 20000, seed: int = 0) -> ConditionSpec:
    """Window layout: composer classes from the train split and quantile bins from random train windows."""
    pieces = piece_table(cache_dir)
    classes = composer_classes(pieces, top_k=top_k)
    spec = ConditionSpec(composer_list(classes), [], [], base_id=info.size)
    train = load_dataset(cache_dir, "train", info, spec, context)
    rng = np.random.default_rng(seed)
    feats = np.array([info.features(train.window(int(k))[0])
                      for k in rng.integers(len(train), size=n_samples)])
    spec.density_edges = fit_edges(feats[:, 1], n_bins)
    spec.dynamics_edges = fit_edges(feats[:, 2], n_bins)
    return spec


def composer_classes_by_hours(pieces: pd.DataFrame, min_hours: float) -> dict[str, str]:
    """Composers with at least ``min_hours`` keep their name, all others and arrangements ('A / B') are OTHER."""
    names = pieces["canonical_composer"]
    base = names.where(~names.str.contains(" / ", regex=False), OTHER)
    hours = pieces["duration"].groupby(base).sum() / 3600
    keep = set(hours[(hours >= min_hours) & (hours.index != OTHER)].index)
    return {name: (b if b in keep else OTHER) for name, b in zip(names, base)}


def sources_of(pieces: pd.DataFrame) -> list[str]:
    return list(pieces[SOURCE_COLUMN]) if SOURCE_COLUMN in pieces else [MAESTRO_SOURCE] * len(pieces)


def build_mixed_spec(cache_dirs: list, info: TokenInfo, context: int, conditions: dict,
                     n_samples: int = 20000, seed: int = 0) -> ConditionSpec:
    """Spec for training on several caches (segment layout, optionally with a source token).

    Composer classes: at least ``min_composer_hours`` over the train splits of all caches.
    Sources: every source of the caches. Density and dynamics bins: quantiles over the complete
    segments of random train windows of the first cache (MAESTRO), so the levels keep their meaning.
    """
    pieces = [pd.read_csv(Path(c) / "train" / "pieces.csv") for c in cache_dirs]
    every = pd.concat([p[["canonical_composer", "duration"]] for p in pieces], ignore_index=True)
    composers = composer_list(composer_classes_by_hours(every, conditions["min_composer_hours"]))
    slugs = [composer_slug(c) for c in composers]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"composer classes share a token name: {sorted(s for s in slugs if slugs.count(s) > 1)}")
    sources = sorted({s for p in pieces for s in sources_of(p)}) if conditions.get("sources") else []
    spec = ConditionSpec(composers, [], [], base_id=info.size, sources=sources, segment_s=conditions.get("segment_s"))
    first = load_dataset(cache_dirs[0], "train", info, spec, context)
    rng = np.random.default_rng(seed)
    density, velocity = [], []
    for k in rng.integers(len(first), size=n_samples):
        music = first.window(int(k))[0]
        if spec.segmented:
            f = segment_features(music, info, spec.segment_s)
            full = f["span"] >= spec.segment_s - 1e-9
            density.append(f["density"][full])
            velocity.append(f["velocity"][full])
        else:
            _, d, v = info.features(music)
            density.append([d])
            velocity.append([v])
    spec.density_edges = fit_edges(np.concatenate(density), conditions["bins"])
    spec.dynamics_edges = fit_edges(np.concatenate(velocity), conditions["bins"])
    return spec


def load_dataset(cache_dir, split: str, info: TokenInfo, spec: ConditionSpec, context: int) -> WindowDataset:
    """Windows of one split; composers that are not a class in ``spec`` count as OTHER."""
    tokens, offsets, pieces = load_split(cache_dir, split)
    label_of = {label: i for i, label in enumerate(spec.composers)}
    composer_idx = np.array([label_of.get(c, label_of[OTHER]) for c in pieces["canonical_composer"]])
    source_idx = None
    if spec.sources:
        index = {s: i for i, s in enumerate(spec.sources)}
        source_idx = np.array([index.get(s, -1) for s in sources_of(pieces)])
    return WindowDataset(tokens, offsets, composer_idx, info, music_len=context + 1 - spec.prefix_len,
                         source_idx=source_idx)

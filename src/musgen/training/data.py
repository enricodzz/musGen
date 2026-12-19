"""Training data from the token cache: random windows, token-level augmentation, condition labels.

A training sequence is ``prefix (one token per attribute) + music window`` with
``len(prefix) + len(window) = context + 1`` (inputs = seq[:-1], targets = seq[1:]).
Windows start at a TimeShift token (or at the piece start, then with BOS) and may run into the
end of the piece (then EOS and padding). Augmentation maps token ids through lookup tables, so it
costs almost nothing; condition labels are measured on the augmented window, so they always fit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.maestro import OTHER, SPLITS, composer_classes
from ..tokenization.cache import load_split
from .conditions import ConditionSpec, composer_list

IGNORE = -100
PIANO_RANGE = (21, 108)
TIMESHIFT, PITCH, VELOCITY, DURATION = 1, 2, 3, 4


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


class WindowDataset:
    """All valid window starts of one split (uniform over starts = weighted by piece length)."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray, composer_idx: np.ndarray,
                 info: TokenInfo, music_len: int):
        self.tokens, self.offsets, self.composer_idx = tokens, offsets, composer_idx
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
    def __init__(self, dataset: WindowDataset, spec: ConditionSpec, context: int,
                 augment: dict | None = None, cond_dropout: dict | None = None):
        self.ds, self.spec, self.info = dataset, spec, dataset.info
        self.P = spec.prefix_len
        self.seq_len = context + 1
        if dataset.music_len != self.seq_len - self.P:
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

    def labels(self, music: np.ndarray, piece: int) -> tuple[int | None, int | None, int | None]:
        n, density, velocity = self.info.features(music)
        composer = int(self.ds.composer_idx[piece])
        return (
            composer if composer >= 0 else None,
            self.spec.density_level(density) if n >= 2 else None,
            self.spec.dynamics_level(velocity) if n >= 1 else None,
        )

    def _drop(self, labels, rng):
        if rng.random() < self.p_all:
            return (None, None, None)
        return tuple(None if rng.random() < self.p_each else x for x in labels)

    def make(self, batch_size: int, rng: np.random.Generator, train: bool = True, conditioned: bool = True):
        """Inputs and targets, both (batch_size, context). ``train`` enables augmentation and dropout."""
        seqs = np.full((batch_size, self.seq_len), self.info.pad_id, np.int64)
        for i in range(batch_size):
            music, piece = self.ds.window(int(rng.integers(len(self.ds))))
            if train:
                music = self._augment(music, rng)
            labels = self.labels(music, piece) if conditioned else (None, None, None)
            if train:
                labels = self._drop(labels, rng)
            seq = np.concatenate([self.spec.prefix_ids(*labels), music])
            seqs[i, :len(seq)] = seq
        x, y = seqs[:, :-1], seqs[:, 1:].copy()
        y[:, : self.P - 1] = IGNORE
        y[(y == self.info.pad_id) | (y == self.info.bos_id)] = IGNORE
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
    """Composer classes from the train split and quantile bins from random train windows."""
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


def load_dataset(cache_dir, split: str, info: TokenInfo, spec: ConditionSpec, context: int) -> WindowDataset:
    """Windows of one split; composers that are not a class in ``spec`` count as OTHER."""
    tokens, offsets, pieces = load_split(cache_dir, split)
    label_of = {label: i for i, label in enumerate(spec.composers)}
    composer_idx = np.array([label_of.get(c, label_of[OTHER]) for c in pieces["canonical_composer"]])
    return WindowDataset(tokens, offsets, composer_idx, info, music_len=context + 1 - spec.prefix_len)

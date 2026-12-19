"""Tokenizer configs (JSON files in ``configs/tokenizer``) -> MidiTok tokenizers."""

from __future__ import annotations

import json
from pathlib import Path

import miditok
from symusic import Score

from ..data.midi import SUSTAIN_MODES

MAESTRO_BPM = 120.0  # every MAESTRO file has exactly one tempo event: 120 BPM (placeholder)


def load_config(path: str | Path) -> dict:
    """Read a tokenizer config. Required keys: name, tokenizer, sustain, miditok."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = {"name", "tokenizer", "sustain", "miditok"} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    if cfg["sustain"] not in SUSTAIN_MODES:
        raise ValueError(f"{path}: sustain must be one of {SUSTAIN_MODES}")
    if cfg["sustain"] == "tokens" and not cfg["miditok"].get("use_sustain_pedals"):
        raise ValueError(f"{path}: sustain='tokens' needs miditok.use_sustain_pedals=true")
    if cfg["sustain"] != "tokens" and cfg["miditok"].get("use_sustain_pedals"):
        raise ValueError(f"{path}: use_sustain_pedals only makes sense with sustain='tokens'")
    return cfg


def _beat_res(spec: dict) -> dict[tuple[int, int], int]:
    """JSON keys like "0_4" -> MidiTok tuple keys (0, 4)."""
    return {tuple(int(x) for x in key.split("_")): int(res) for key, res in spec.items()}


def build_tokenizer(cfg: dict) -> miditok.MusicTokenizer:
    params = dict(cfg["miditok"])
    params["pitch_range"] = tuple(params["pitch_range"])
    params["beat_res"] = _beat_res(params["beat_res"])
    tokenizer_cls = getattr(miditok, cfg["tokenizer"])
    return tokenizer_cls(miditok.TokenizerConfig(**params))


def encode(tokenizer: miditok.MusicTokenizer, score: Score) -> list[int]:
    """Token ids of a single-track (piano) score."""
    seq = tokenizer.encode(score)
    if isinstance(seq, list):
        if len(seq) != 1:
            raise ValueError(f"expected exactly one track, got {len(seq)}")
        seq = seq[0]
    return list(seq.ids)


def decode(tokenizer: miditok.MusicTokenizer, ids) -> Score:
    ids = [int(i) for i in ids]
    return tokenizer.decode(ids if tokenizer.one_token_stream else [ids])


def max_duration_s(tokenizer: miditok.MusicTokenizer, bpm: float = MAESTRO_BPM) -> float:
    """Longest note duration the vocabulary can express, in seconds (MAESTRO: 120 BPM)."""
    beats, pos, res = tokenizer.durations[-1]
    return (beats + pos / res) * 60.0 / bpm


def time_resolution_ms(tokenizer: miditok.MusicTokenizer, bpm: float = MAESTRO_BPM) -> float:
    """Finest time step in milliseconds (MAESTRO: 120 BPM)."""
    return 60_000.0 / bpm / max(tokenizer.config.beat_res.values())

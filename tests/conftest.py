from pathlib import Path

import pytest
from symusic import ControlChange, Note, Score, Tempo, Track

REPO = Path(__file__).resolve().parents[1]


def make_score(notes, controls=(), tpq=480):
    """Single piano track at 120 BPM. notes: (tick, duration, pitch, velocity); controls: (tick, number, value)."""
    score = Score(tpq)
    score.tempos.append(Tempo(0, qpm=120))
    track = Track(name="piano", program=0, is_drum=False)
    for time, duration, pitch, velocity in notes:
        track.notes.append(Note(time, duration, pitch, velocity))
    for time, number, value in controls:
        track.controls.append(ControlChange(time, number, value))
    score.tracks.append(track)
    return score


@pytest.fixture
def tsd_config_path():
    return REPO / "configs" / "tokenizer" / "tsd_v1.json"


def random_notes(rng, seconds=30.0):
    """Random piano notes at 120 BPM / 480 tpq (960 ticks per second)."""
    notes, t = [], 0.2
    while t < seconds:
        for _ in range(int(rng.integers(1, 4))):  # 1-3 notes per onset
            notes.append((round(t * 960), round(rng.uniform(0.1, 1.0) * 960),
                          int(rng.integers(40, 90)), int(rng.integers(30, 100))))
        t += float(rng.uniform(0.05, 0.4))
    return notes


@pytest.fixture
def synthetic_cache(tmp_path, tsd_config_path):
    """A tiny token cache with the same layout as musgen.tokenization.cache.build_cache."""
    import json

    import numpy as np
    import pandas as pd

    from musgen.tokenization.tokenizer import build_tokenizer, encode, load_config

    cfg = load_config(tsd_config_path)
    tok = build_tokenizer(cfg)
    out = tmp_path / "cache" / cfg["name"]
    out.mkdir(parents=True)
    tok.save(out)
    (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rng = np.random.default_rng(0)
    composers = ["Frédéric Chopin", "Johann Sebastian Bach", "Franz Liszt", "Johann Sebastian Bach / Ferruccio Busoni"]
    for split, n in (("train", 8), ("validation", 3), ("test", 2)):
        all_ids, offsets, rows = [], [0], []
        for i in range(n):
            ids = encode(tok, make_score(random_notes(rng)))
            all_ids.extend(ids)
            offsets.append(len(all_ids))
            rows.append({"midi_filename": f"{split}_{i}.midi", "canonical_composer": composers[i % len(composers)],
                         "canonical_title": f"Piece {i}", "year": 2020, "duration": 30.0,
                         "n_tokens": len(ids), "n_notes": 0})
        (out / split).mkdir()
        np.save(out / split / "tokens.npy", np.array(all_ids, dtype=np.uint16))
        np.save(out / split / "offsets.npy", np.array(offsets, dtype=np.int64))
        pd.DataFrame(rows).to_csv(out / split / "pieces.csv", index=False)
    return out

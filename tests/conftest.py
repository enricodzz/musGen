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

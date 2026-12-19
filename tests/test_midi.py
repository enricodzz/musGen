import numpy as np
import pytest

from conftest import make_score
from musgen.data.midi import (
    apply_sustain,
    bake_sustain,
    excerpt,
    note_array,
    pedal_intervals,
    prepare_score,
    strip_sustain,
)


def test_pedal_intervals_threshold_and_open_end():
    times = np.array([0, 10, 20, 30, 40])
    values = np.array([30, 70, 100, 20, 90])  # up, down, down (half pedal), up, down until the end
    assert pedal_intervals(times, values, end=100).tolist() == [[10, 30], [40, 100]]


def test_pedal_intervals_empty():
    assert pedal_intervals(np.array([]), np.array([]), end=5).shape == (0, 2)


def test_apply_sustain_semantics():
    # pedal down in [100, 300)
    starts = np.array([0, 0, 200, 250])
    ends = np.array([50, 150, 350, 280])
    pitches = np.array([60, 62, 64, 62])
    new_ends = apply_sustain(starts, ends, pitches, np.array([[100, 300]]))
    # 60: released before the pedal -> unchanged
    # 62 (first): released while down -> would last to 300, but 62 is struck again at 250
    # 64: released after the pedal went up -> unchanged
    # 62 (second): released while down -> extended to the pedal release
    assert new_ends.tolist() == [50, 250, 350, 300]


def test_apply_sustain_keeps_minimum_duration():
    new_ends = apply_sustain(np.array([0, 0]), np.array([100, 100]), np.array([60, 60]), np.zeros((0, 2)))
    assert new_ends.tolist() == [1, 100]


def test_bake_sustain_on_score():
    score = make_score(
        notes=[(0, 100, 60, 80), (480, 50, 62, 70)],
        controls=[(40, 64, 127), (400, 64, 0), (450, 64, 100), (900, 64, 10), (10, 67, 127)],
    )
    baked = bake_sustain(score)
    notes = baked.tracks[0].notes
    assert [(n.time, n.duration) for n in notes] == [(0, 400), (480, 420)]
    assert [c.number for c in baked.tracks[0].controls] == [67]  # CC64 removed, una corda kept
    assert [n.duration for n in score.tracks[0].notes] == [100, 50]  # input untouched


def test_strip_sustain_keeps_durations():
    score = make_score(notes=[(0, 100, 60, 80)], controls=[(40, 64, 127), (400, 64, 0)])
    stripped = strip_sustain(score)
    assert stripped.tracks[0].notes[0].duration == 100
    assert len(stripped.tracks[0].controls) == 0


def test_prepare_score_rejects_unknown_mode():
    with pytest.raises(ValueError):
        prepare_score(make_score(notes=[(0, 10, 60, 80)]), "sometimes")


def test_excerpt_keeps_notes_ringing_past_the_end():
    # 960 ticks per second: a 2 s note at 0.5 s and a short note at 1.5 s; excerpt [0.25 s, 1.25 s)
    notes = excerpt(make_score(notes=[(480, 1920, 60, 80), (1440, 100, 62, 80)]), 0.25, 1.0).tracks[0].notes
    assert len(notes) == 1
    assert notes[0].time == pytest.approx(0.25) and notes[0].duration == pytest.approx(2.0)


def test_note_array_in_seconds():
    # 120 BPM, 480 ticks per quarter -> 960 ticks per second
    arr = note_array(make_score(notes=[(480, 240, 64, 70), (0, 960, 60, 80)]))
    assert arr["onset"].tolist() == [0.0, 0.5]
    assert arr["duration"].tolist() == [1.0, 0.25]
    assert arr["pitch"].tolist() == [60, 64]

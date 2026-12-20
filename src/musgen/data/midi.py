"""Loading MAESTRO MIDI with symusic and preparing it for tokenization.

MAESTRO notes are the physical key presses. While the sustain pedal (CC64) is down, released
keys keep sounding (in MAESTRO the pedal is down ~68 % of the time). ``bake_sustain`` moves that
information into the note durations (Magenta/note_seq semantics), so the tokenizer does not need
pedal tokens and the model still learns how long notes actually sound.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from symusic import ControlChange, Note, Pedal, Score, Tempo, Track

SUSTAIN_CC = 64
PEDAL_THRESHOLD = 64  # value >= 64 means "down"; symusic derives its Pedal objects the same way
SUSTAIN_MODES = ("bake", "tokens", "none")
FIXED_BPM = 120.0  # MAESTRO's placeholder tempo; the tokenizer's time grid assumes it


def load_score(path: str | Path) -> Score:
    return Score.from_file(str(path))


def is_normalized(score: Score, bpm: float = FIXED_BPM) -> bool:
    """At most one track and at most one tempo event, ``bpm`` at time 0 (like every MAESTRO file)."""
    return len(score.tracks) <= 1 and len(score.tempos) <= 1 and \
        all(t.time == 0 and abs(t.qpm - bpm) < 1e-3 for t in score.tempos)


def normalize_score(score: Score, bpm: float = FIXED_BPM) -> Score:
    """One piano track at a single tempo of ``bpm``, so that ticks mean the same seconds as in MAESTRO.

    The tokenizer counts time in beats and assumes MAESTRO's fixed 120 BPM. Files with other or
    changing tempos are re-timed through seconds; the notes and control changes of all non-drum
    tracks are merged into one track. Files that already fit are returned unchanged.
    """
    if is_normalized(score, bpm):
        return score
    sec = score.to("second")
    ticks_per_s = score.tpq * bpm / 60.0
    tracks = [t for t in sec.tracks if not t.is_drum]
    notes = [t.notes.numpy() for t in tracks]
    controls = [t.controls.numpy() for t in tracks]

    def cat(parts, key, dtype):
        return np.concatenate([p[key] for p in parts]).astype(dtype) if parts else np.zeros(0, dtype)

    start = np.rint(cat(notes, "time", np.float64) * ticks_per_s).astype(np.int64)
    end = np.rint((cat(notes, "time", np.float64) + cat(notes, "duration", np.float64)) * ticks_per_s).astype(np.int64)
    pitch, velocity = cat(notes, "pitch", np.int8), cat(notes, "velocity", np.int8)
    order = np.lexsort((pitch, start))
    cc_time = np.rint(cat(controls, "time", np.float64) * ticks_per_s).astype(np.int32)
    cc_order = np.argsort(cc_time, kind="stable")

    out = Score(score.tpq)
    out.tempos.append(Tempo(0, bpm))
    track = Track("Piano", 0, False)
    track.notes = Note.from_numpy(time=start[order].astype(np.int32),
                                  duration=np.maximum(end - start, 1)[order].astype(np.int32),
                                  pitch=pitch[order], velocity=velocity[order])
    track.controls = ControlChange.from_numpy(time=cc_time[cc_order], number=cat(controls, "number", np.uint8)[cc_order],
                                              value=cat(controls, "value", np.uint8)[cc_order])
    out.tracks.append(track)
    return out


def pedal_intervals(times: np.ndarray, values: np.ndarray, end: float,
                    threshold: int = PEDAL_THRESHOLD) -> np.ndarray:
    """``(n, 2)`` array of ``[down, up)`` intervals from time-sorted CC64 events.

    A pedal that is still down at the end of the piece is released at ``end``.
    """
    times = np.asarray(times)
    down = np.asarray(values) >= threshold
    prev = np.concatenate([[False], down[:-1]])
    starts = times[down & ~prev]
    stops = times[~down & prev]
    if len(stops) < len(starts):
        stops = np.append(stops, end)
    return np.stack([starts, stops], axis=1) if len(starts) else np.zeros((0, 2), times.dtype)


def apply_sustain(starts: np.ndarray, ends: np.ndarray, pitches: np.ndarray,
                  intervals: np.ndarray, min_duration: float = 1) -> np.ndarray:
    """Return new note ends with the sustain pedal applied.

    A key released while the pedal is down sounds until the pedal is released. A key that is
    struck again ends the previous note of the same pitch.
    """
    starts = np.asarray(starts)
    new_ends = np.asarray(ends).copy()
    if len(intervals) and len(new_ends):
        idx = np.searchsorted(intervals[:, 0], new_ends, side="right") - 1
        valid = idx >= 0
        inside = np.zeros(len(new_ends), bool)
        inside[valid] = new_ends[valid] < intervals[idx[valid], 1]
        new_ends[inside] = np.maximum(new_ends[inside], intervals[idx[inside], 1])
    order = np.lexsort((starts, pitches))
    p, s, e = np.asarray(pitches)[order], starts[order], new_ends[order]
    clash = (p[1:] == p[:-1]) & (e[:-1] > s[1:])
    head = e[:-1]
    head[clash] = s[1:][clash]
    new_ends[order] = e
    return np.maximum(new_ends, starts + min_duration)


def _empty_pedals():
    return Pedal.from_numpy(time=np.zeros(0, np.int32), duration=np.zeros(0, np.int32))


def bake_sustain(score: Score) -> Score:
    """Copy of ``score`` with the sustain pedal baked into note durations and CC64 removed."""
    out = score.copy()
    end = out.end()
    for track in out.tracks:
        notes = track.notes.numpy()
        cc = track.controls.numpy()
        is_sustain = cc["number"] == SUSTAIN_CC
        if len(notes["time"]):
            order = np.argsort(cc["time"][is_sustain], kind="stable")
            intervals = pedal_intervals(cc["time"][is_sustain][order].astype(np.int64),
                                        cc["value"][is_sustain][order], end)
            starts = notes["time"].astype(np.int64)
            ends = starts + notes["duration"].astype(np.int64)
            new_ends = apply_sustain(starts, ends, notes["pitch"].astype(np.int64), intervals)
            track.notes = Note.from_numpy(time=notes["time"], duration=(new_ends - starts).astype(np.int32),
                                          pitch=notes["pitch"], velocity=notes["velocity"])
        keep = ~is_sustain
        track.controls = ControlChange.from_numpy(time=cc["time"][keep], number=cc["number"][keep],
                                                  value=cc["value"][keep])
        track.pedals = _empty_pedals()
    return out


def strip_sustain(score: Score) -> Score:
    """Copy of ``score`` without any sustain information (raw key durations only)."""
    out = score.copy()
    for track in out.tracks:
        cc = track.controls.numpy()
        keep = cc["number"] != SUSTAIN_CC
        track.controls = ControlChange.from_numpy(time=cc["time"][keep], number=cc["number"][keep],
                                                  value=cc["value"][keep])
        track.pedals = _empty_pedals()
    return out


def prepare_score(score: Score, sustain: str = "bake") -> Score:
    """Bring a MAESTRO score into the form the tokenizer sees.

    ``bake``: pedal baked into durations (default). ``tokens``: unchanged, for tokenizers with
    ``use_sustain_pedals``. ``none``: pedal dropped (to hear what is lost).
    """
    if sustain == "bake":
        return bake_sustain(score)
    if sustain == "none":
        return strip_sustain(score)
    if sustain == "tokens":
        return score.copy()
    raise ValueError(f"sustain must be one of {SUSTAIN_MODES}, got {sustain!r}")


def note_array(score: Score) -> dict[str, np.ndarray]:
    """All notes in seconds, sorted by onset then pitch.

    Returns ``onset``, ``duration`` (float64 seconds), ``pitch`` and ``velocity`` (int16).
    """
    sec = score.to("second")
    parts = [t.notes.numpy() for t in sec.tracks if len(t.notes)]
    if not parts:
        empty_f, empty_i = np.zeros(0, np.float64), np.zeros(0, np.int16)
        return {"onset": empty_f, "duration": empty_f, "pitch": empty_i, "velocity": empty_i}
    onset = np.concatenate([p["time"] for p in parts]).astype(np.float64)
    duration = np.concatenate([p["duration"] for p in parts]).astype(np.float64)
    pitch = np.concatenate([p["pitch"] for p in parts]).astype(np.int16)
    velocity = np.concatenate([p["velocity"] for p in parts]).astype(np.int16)
    order = np.lexsort((pitch, onset))
    return {"onset": onset[order], "duration": duration[order], "pitch": pitch[order],
            "velocity": velocity[order]}


def excerpt(score: Score, start_s: float, length_s: float) -> Score:
    """Notes starting in ``[start_s, start_s + length_s)``, shifted to start at 0 (in seconds).

    Notes may ring past the end of the excerpt: symusic's ``clip_end=True`` would drop them
    (not shorten them), which removes the last notes of long, pedalled passages.
    """
    sec = score.to("second")
    return sec.clip(start_s, start_s + length_s, clip_end=False).shift_time(-start_s)

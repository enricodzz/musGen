"""Dataset audit: what MAESTRO's MIDI files actually contain.

Answers the questions that drive tokenizer and conditioning choices: are tempo, meter and key
real or placeholders, how much the pedals matter, how fine the timing is, and whether musical
features vary more between pieces or within them.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .midi import PEDAL_THRESHOLD, SUSTAIN_CC, bake_sustain, load_score, pedal_intervals

WINDOW_S = 30.0
UNA_CORDA_CC = 67
_LIST_FIELDS = ("window_density", "window_velocity", "cc_counts")


def _notes(score):
    parts = [t.notes.numpy() for t in score.tracks if len(t.notes)]
    keys = ("time", "duration", "pitch", "velocity")
    return {k: np.concatenate([p[k] for p in parts]).astype(np.float64) for k in keys}


def _controls(score):
    parts = [t.controls.numpy() for t in score.tracks if len(t.controls)]
    if not parts:
        return {"time": np.zeros(0), "number": np.zeros(0, int), "value": np.zeros(0, int)}
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("time", "number", "value")}
    order = np.argsort(out["time"], kind="stable")
    return {k: v[order] for k, v in out.items()}


def _pedal(cc, number, end):
    sel = cc["number"] == number
    t, v = cc["time"][sel].astype(np.float64), cc["value"][sel].astype(int)
    intervals = pedal_intervals(t, v, end)
    down = (v >= PEDAL_THRESHOLD).astype(int)
    changes = int(np.abs(np.diff(np.concatenate([[0], down]))).sum())
    share = float((intervals[:, 1] - intervals[:, 0]).sum() / end) if len(intervals) else 0.0
    return v, changes, share


def audit_file(path: str) -> dict:
    """Statistics of one MIDI file (tempo/meter/key meta, pedals, timing, features)."""
    score = load_score(path)
    sec = score.to("second")
    notes = _notes(sec)
    baked = _notes(bake_sustain(score).to("second"))
    cc = _controls(sec)
    dur = float(sec.end())
    onset, pitch, vel = notes["time"], notes["pitch"], notes["velocity"]

    sus_values, sus_changes, sus_share = _pedal(cc, SUSTAIN_CC, dur)
    _, _, una_corda_share = _pedal(cc, UNA_CORDA_CC, dur)
    ioi = np.diff(np.sort(onset))

    n_win = max(1, int(dur // WINDOW_S))
    win = np.minimum((onset // WINDOW_S).astype(int), n_win - 1)
    lengths = np.full(n_win, WINDOW_S)
    lengths[-1] = dur - WINDOW_S * (n_win - 1)
    counts = np.bincount(win, minlength=n_win)
    win_vel = np.bincount(win, weights=vel, minlength=n_win) / np.maximum(counts, 1)

    return {
        "path": str(path),
        "tpq": score.tpq,
        "n_tracks": len(score.tracks),
        "n_note_tracks": sum(1 for t in score.tracks if len(t.notes)),
        "programs": tuple(sorted({t.program for t in score.tracks})),
        "n_tempos": len(score.tempos),
        "tempo_bpm": tuple(sorted({round(t.qpm, 2) for t in score.tempos})),
        "time_signatures": tuple(sorted({(t.numerator, t.denominator) for t in score.time_signatures})),
        "n_key_signatures": len(score.key_signatures),
        "duration_s": dur,
        "n_notes": len(onset),
        "pitch_min": int(pitch.min()),
        "pitch_max": int(pitch.max()),
        "velocity_min": int(vel.min()),
        "velocity_max": int(vel.max()),
        "density": len(onset) / dur,
        "mean_velocity": float(vel.mean()),
        "pitch_p5": float(np.percentile(pitch, 5)),
        "pitch_p95": float(np.percentile(pitch, 95)),
        "cc64_halfpedal": int(((sus_values > 0) & (sus_values < 127)).sum()),
        "sustain_changes": sus_changes,
        "sustain_share": sus_share,
        "una_corda_share": una_corda_share,
        "median_dur_raw": float(np.median(notes["duration"])),
        "median_dur_baked": float(np.median(baked["duration"])),
        "polyphony_raw": float(notes["duration"].sum() / dur),
        "polyphony_baked": float(baked["duration"].sum() / dur),
        "ioi_lt_30ms": float((ioi < 0.030).mean()),
        "ioi_lt_62ms": float((ioi < 0.0625).mean()),
        "cc_counts": dict(Counter(cc["number"].astype(int).tolist())),
        "window_density": (counts / lengths).tolist(),
        "window_velocity": win_vel.tolist(),
    }


def _within_share(groups) -> float:
    """Share of the total variance that lies within groups (here: within pieces)."""
    groups = [np.asarray(g, float) for g in groups if len(g) > 1]
    values = np.concatenate(groups)
    total = np.sum((values - values.mean()) ** 2)
    within = sum(np.sum((g - g.mean()) ** 2) for g in groups)
    return float(within / total)


def _count(values) -> dict:
    return {str(k): v for k, v in Counter(values).most_common()}


def summarize(rows: list[dict]) -> dict:
    total_s = sum(r["duration_s"] for r in rows)
    cc_total = Counter()
    for r in rows:
        cc_total.update(r["cc_counts"])
    median = lambda key: float(np.median([r[key] for r in rows]))  # noqa: E731
    return {
        "files": len(rows),
        "hours": round(total_s / 3600, 1),
        "notes": int(sum(r["n_notes"] for r in rows)),
        "notes_per_s": round(sum(r["n_notes"] for r in rows) / total_s, 2),
        "ticks_per_quarter": _count(r["tpq"] for r in rows),
        "tempo_events_per_file": _count(r["n_tempos"] for r in rows),
        "tempo_bpm": _count(r["tempo_bpm"] for r in rows),
        "time_signatures": _count(r["time_signatures"] for r in rows),
        "files_with_key_signature": sum(r["n_key_signatures"] > 0 for r in rows),
        "programs": _count(r["programs"] for r in rows),
        "note_tracks_per_file": _count(r["n_note_tracks"] for r in rows),
        "pitch_range": [min(r["pitch_min"] for r in rows), max(r["pitch_max"] for r in rows)],
        "velocity_range": [min(r["velocity_min"] for r in rows), max(r["velocity_max"] for r in rows)],
        "cc_events": {str(k): v for k, v in sorted(cc_total.items())},
        "cc_events_per_s": {str(k): round(v / total_s, 2) for k, v in sorted(cc_total.items())},
        "cc64_halfpedal_share": round(sum(r["cc64_halfpedal"] for r in rows) / max(1, cc_total.get(SUSTAIN_CC, 0)), 3),
        "sustain_changes_per_s": round(sum(r["sustain_changes"] for r in rows) / total_s, 2),
        "median_sustain_share": round(median("sustain_share"), 3),
        "files_with_una_corda": sum(r["cc_counts"].get(UNA_CORDA_CC, 0) > 0 for r in rows),
        "median_una_corda_share": round(median("una_corda_share"), 3),
        "median_note_duration_s": {"raw": round(median("median_dur_raw"), 3),
                                   "sustain_baked": round(median("median_dur_baked"), 3)},
        "median_polyphony": {"raw": round(median("polyphony_raw"), 2),
                             "sustain_baked": round(median("polyphony_baked"), 2)},
        "onset_gap_share": {"<30ms": round(median("ioi_lt_30ms"), 3), "<62.5ms": round(median("ioi_lt_62ms"), 3)},
        "within_piece_variance_share": {
            "density": round(_within_share([r["window_density"] for r in rows]), 3),
            "velocity": round(_within_share([r["window_velocity"] for r in rows]), 3),
        },
    }


def audit_dataset(paths, workers: int = 1) -> tuple[pd.DataFrame, dict]:
    """Audit all files. Returns (one row per file, dataset summary).

    ~25 ms per file, so one process is usually fastest (process start-up costs more).
    """
    paths = [str(p) for p in paths]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(tqdm(ex.map(audit_file, paths, chunksize=8), total=len(paths), desc="Audit"))
    else:
        rows = [audit_file(p) for p in tqdm(paths, desc="Audit")]
    per_file = pd.DataFrame([{k: v for k, v in r.items() if k not in _LIST_FIELDS} for r in rows])
    return per_file, summarize(rows)


def format_report(s: dict) -> str:
    """Human-readable (German) summary of ``summarize`` output."""
    cc = s["cc_events_per_s"]
    lines = [
        f"Dateien: {s['files']} | Stunden: {s['hours']} | Noten: {s['notes']:_} ({s['notes_per_s']}/s)".replace("_", "."),
        f"Ticks pro Viertel: {s['ticks_per_quarter']}",
        f"Tempo-Events pro Datei: {s['tempo_events_per_file']} | Tempi (BPM): {s['tempo_bpm']}",
        f"Taktarten: {s['time_signatures']} | Dateien mit Tonart-Angabe: {s['files_with_key_signature']}",
        f"Programme: {s['programs']} | Notenspuren pro Datei: {s['note_tracks_per_file']}",
        f"Tonhöhen: {s['pitch_range'][0]}..{s['pitch_range'][1]} | Velocity: {s['velocity_range'][0]}..{s['velocity_range'][1]}",
        f"Control Changes pro Sekunde: {cc} | CC64-Halbpedal-Anteil: {s['cc64_halfpedal_share']:.0%}",
        f"Sustain gedrückt (Median): {s['median_sustain_share']:.0%} der Zeit | binäre Pedalwechsel: {s['sustain_changes_per_s']}/s",
        f"Una corda: in {s['files_with_una_corda']} Dateien, Median {s['median_una_corda_share']:.0%} der Zeit",
        f"Mediane Notendauer: roh {s['median_note_duration_s']['raw']} s | mit Pedal {s['median_note_duration_s']['sustain_baked']} s",
        f"Polyphonie: roh {s['median_polyphony']['raw']} | mit Pedal {s['median_polyphony']['sustain_baked']}",
        f"Onset-Abstand zum Vorgänger < 30 ms: {s['onset_gap_share']['<30ms']:.0%} | < 62,5 ms: {s['onset_gap_share']['<62.5ms']:.0%}",
        "Varianzanteil innerhalb der Stücke (30-s-Fenster): "
        f"Dichte {s['within_piece_variance_share']['density']:.0%} | Velocity {s['within_piece_variance_share']['velocity']:.0%}",
    ]
    return "\n".join(lines)

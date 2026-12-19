import numpy as np

from conftest import make_score
from musgen.data.midi import note_array
from musgen.tokenization.roundtrip import compare, match_notes
from musgen.tokenization.tokenizer import (
    build_tokenizer,
    decode,
    encode,
    load_config,
    max_duration_s,
    time_resolution_ms,
)


def test_vocabulary_has_no_placeholder_tokens(tsd_config_path):
    tok = build_tokenizer(load_config(tsd_config_path))
    assert not any(t.startswith(("Tempo", "TimeSig", "PitchDrum", "Pedal")) for t in tok.vocab)
    assert abs(time_resolution_ms(tok) - 20.833) < 0.01
    assert max_duration_s(tok) == 6.0


def test_roundtrip_of_off_grid_notes(tsd_config_path):
    # 300 notes on a 137 ms spacing (deliberately off the 20.8 ms grid); same pitch repeats every ~12 s
    notes = [(round(i * 0.137 * 960), round(0.3 * 960), 21 + (i * 7) % 88, 20 + (i * 13) % 100) for i in range(300)]
    score = make_score(notes)
    tok = build_tokenizer(load_config(tsd_config_path))
    decoded = decode(tok, encode(tok, score))
    m = compare(note_array(score), note_array(decoded), max_duration_s(tok))
    assert m["recall"] == 1.0 and m["precision"] == 1.0
    assert m["onset_err_ms_max"] <= 21.0  # at most one grid step
    assert m["vel_err_mean"] <= 2.0  # 32 velocity bins


def test_match_notes_same_pitch_and_tolerance():
    ref_on, ref_p = np.array([0.0, 1.0, 2.0]), np.array([60, 60, 62])
    est_on, est_p = np.array([0.01, 2.04, 1.5]), np.array([60, 62, 60])
    ri, ei = match_notes(ref_on, ref_p, est_on, est_p, tol=0.05)
    assert sorted(zip(ri.tolist(), ei.tolist())) == [(0, 0), (2, 1)]

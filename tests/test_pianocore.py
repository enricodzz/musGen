import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from symusic import Note, Score, Tempo, Track

from conftest import make_score, random_notes
from musgen.data import pianocore as pc
from musgen.data.midi import is_normalized, normalize_score, note_array
from musgen.tokenization.cache import build_cache, load_split
from musgen.tokenization.tokenizer import load_config


# ---- names and catalogue numbers ---------------------------------------------------------------
def test_fold_and_composer_names():
    assert pc.fold("Études_d’exécution  transcendante – S.139") == "etudes d'execution transcendante - s.139"
    assert pc.composer_name("Chopin,_Frédéric") == "Frédéric Chopin"
    assert pc.composer_name("Beethoven,_Ludwig_van") == "Ludwig van Beethoven"
    assert pc.composer_name("Scriabin,_Aleksandr") == "Alexander Scriabin"  # MAESTRO spelling


@pytest.mark.parametrize("title, keys", [
    ("Nocturne in C-sharp Minor, Op. 27 No. 1", {("op", "27", "1")}),
    ("Prelude Op. 32/5", {("op", "32", "5")}),
    ("Mazurka in D Major, Op. 33, No. 2", {("op", "33", "2")}),
    ("Prelude and Fugue in D-sharp Minor, WTC II, BWV 877", {("bwv", "877")}),
    ("The_Well-Tempered_Clavier,_Book_I,_BWV_846-869", set()),  # a range is no single work
    ("Hungarian Rhapsody No. 12, S. 244/12", {("s", "244", "12")}),
    ("Son. Hob. XVI:39", {("hob", "xvi", "39")}),
    ("Sonata in A Minor, D784", {("d", "784")}),
    ("Sonata in B-flat Major, K. 333, 1st mov.", {("k", "333")}),
    ("Andante favori in F Major, WoO 57", {("woo", "57")}),
    ("Sonata in D major", set()),
])
def test_catalogue_keys(title, keys):
    assert pc.catalogue_keys(title) == keys


def test_numbers_and_expanded_work_keys():
    assert pc.movement_number("2._Prelude_in_C_sharp_minor") == "2"
    assert pc.movement_number("No.11_in_A_minor_\"Winter_Wind\"") == "11"
    assert pc.movement_number("Nocturne_No.7_in_C_sharp_minor,_Larghetto") == "7"
    assert pc.movement_number("Fugue") is None
    base, expanded = pc.work_keys("Hungarian_Rhapsody_No.2_in_C_sharp_minor,_S.244", "")
    assert base == {("s", "244")} and ("s", "244", "2") in expanded
    base, expanded = pc.work_keys("Piano_Sonata_No.14_in_C_sharp_minor,_Op.27_No.2", "1._Adagio_sostenuto")
    assert expanded == base == {("op", "27", "2")}  # keys with their own number are not expanded


# ---- MAESTRO held-out works ----------------------------------------------------------------------
def _meta(rows):
    df = pd.DataFrame(rows, columns=["id", "composer", "composition", "movement", "split", "prob_high_quality"])
    df["movement"] = df["movement"].fillna("")
    df["work"] = df["composer"] + "|" + df["composition"] + "|" + df["movement"]
    df["composer_name"] = df["composer"].map(pc.composer_name)
    df["tier_b"], df["quality_label"], df["performance_dataset"] = True, "high quality", "Aria-MIDI"
    df["performance_duration"], df["capture_model"] = 100.0, "Aria-AMT"
    df["performance_midi_path"] = df["id"] + ".mid"
    return df


CHOPIN = "Chopin,_Frédéric"
META = _meta([
    ("PianoCoRe_1", CHOPIN, "12_Études,_Op.25", "No.11_in_A_minor", "train", 0.9),
    ("PianoCoRe_2", CHOPIN, "12_Études,_Op.25", "No.12_in_C_minor", "train", 0.9),
    ("PianoCoRe_3", CHOPIN, "12_Études,_Op.25", "", "train", 0.9),  # complete performance of the opus
    ("PianoCoRe_4", CHOPIN, "Nocturnes,_Op.27", "Nocturne_No.7_in_C_sharp_minor", "train", 0.9),
    ("PianoCoRe_5", CHOPIN, "Nocturnes,_Op.27", "Nocturne_No.8_in_D_flat_major", "train", 0.9),
    ("PianoCoRe_6", CHOPIN, "Mazurkas,_Op.33", "1._Mesto", "train", 0.9),
    ("PianoCoRe_7", CHOPIN, "Mazurkas,_Op.33", "2._Vivace", "train", 0.9),
    ("PianoCoRe_8", "Debussy,_Claude", "Suite_bergamasque,_L.75", "3._Clair_de_lune", "train", 0.9),
    ("PianoCoRe_9", "Debussy,_Claude", "Estampes,_L.100", "1._Pagodes", "train", 0.9),
])
MAESTRO = pd.DataFrame({
    "canonical_composer": ["Frédéric Chopin"] * 4 + ["Claude Debussy"] * 3,
    "canonical_title": ["Etude Op. 25 No. 11", "Nocturne Op. 27 No. 1 in C-sharp Minor", "Mazurka Op. 33 No. 4",
                        "Etude Op. 25 No. 12", "SuiteBergamasque", "Lilac", "Estampes (Complete)"],
    "split": ["test", "validation", "test", "train", "test", "test", "train"],
})
EMPTY = pd.DataFrame(columns=["maestro_title", "composer", "composition", "movement", "note"])


def test_heldout_numbers_opus_fallback_and_uncovered():
    matches, uncovered = pc.heldout_works(META, MAESTRO, EMPTY)
    hits = matches.groupby("maestro_title")["work"].apply(set).to_dict()
    # exact piece plus the complete performance of its opus; the train-split title (No. 12) is ignored
    assert hits["Etude Op. 25 No. 11"] == {f"{CHOPIN}|12_Études,_Op.25|No.11_in_A_minor", f"{CHOPIN}|12_Études,_Op.25|"}
    # Chopin's nocturnes carry their overall number (7, 8): 'Op. 27 No. 1' excludes the whole opus
    assert len(hits["Nocturne Op. 27 No. 1 in C-sharp Minor"]) == 2
    # Op. 33 is numbered 1..2 within itself, so No. 4 is simply not in the data: no fallback
    assert ("Frédéric Chopin", "Mazurka Op. 33 No. 4") in uncovered
    assert ("Claude Debussy", "SuiteBergamasque") in uncovered and ("Claude Debussy", "Lilac") in uncovered
    assert len(uncovered) == 3


def test_heldout_curated_table():
    curated = pd.DataFrame([
        ("SuiteBergamasque", "Debussy,_Claude", "^suite bergamasque", "", ""),
        ("Lilac", "", "", "", "nicht in PianoCoRe"),
        ("Mazurka Op. 33 No. 4", "", "", "", "nicht in PianoCoRe"),
    ], columns=EMPTY.columns)
    matches, uncovered = pc.heldout_works(META, MAESTRO, curated)
    assert uncovered == []
    table = matches[matches["rule"] == "Tabelle"]
    assert set(table["work"]) == {"Debussy,_Claude|Suite_bergamasque,_L.75|3._Clair_de_lune"}
    broken = curated.copy()
    broken.loc[0, "composition"] = "^no such work"
    with pytest.raises(ValueError, match="matches nothing"):
        pc.heldout_works(META, MAESTRO, broken)


def test_select_ranks_and_splits():
    meta = _meta([(f"PianoCoRe_{i}", CHOPIN, "Ballade_No.1,_Op.23", "", "train", p)
                  for i, p in enumerate([0.5, 0.9, 0.7, 0.8])]
                 + [("PianoCoRe_10", CHOPIN, "Berceuse,_Op.57", "", "test", 0.6),
                    ("PianoCoRe_11", CHOPIN, "Berceuse,_Op.57", "", "test", 0.95),
                    ("PianoCoRe_12", CHOPIN, "Barcarolle,_Op.60", "", "train", 0.99)])
    meta.loc[meta["id"] == "PianoCoRe_3", "quality_label"] = "low quality"
    meta.loc[meta["id"] == "PianoCoRe_0", "performance_dataset"] = "ASAP"
    cfg = {"quality_labels": ["high quality"], "exclude_datasets": ["ASAP"], "max_per_work": 2, "validation_per_work": 1}
    sel = pc.select(meta, cfg, excluded_works={f"{CHOPIN}|Barcarolle,_Op.60|"})
    train, val = sel[sel["split"] == "train"], sel[sel["split"] == "validation"]
    assert list(train["id"]) == ["PianoCoRe_1", "PianoCoRe_2"]  # best quality first, filtered rows gone
    assert list(train["rank"]) == [1, 2]
    assert list(val["id"]) == ["PianoCoRe_11"]


def test_load_config_resolves_table(tmp_path):
    (tmp_path / "table.csv").write_text("maestro_title,composer,composition,movement,note\n", encoding="utf-8")
    cfg = {k: [] for k in pc.CONFIG_KEYS} | {"name": "x", "heldout_table": "table.csv"}
    (tmp_path / "sel.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert pc.load_config(tmp_path / "sel.json")["heldout_table"] == str(tmp_path / "table.csv")
    (tmp_path / "bad.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        pc.load_config(tmp_path / "bad.json")


def test_repo_heldout_table_is_well_formed():
    cfg = pc.load_config(Path(__file__).resolve().parents[1] / "configs" / "data" / "pianocore_v1.json")
    table = pd.read_csv(cfg["heldout_table"], dtype=str, keep_default_na=False)
    assert list(table.columns) == list(EMPTY.columns)
    for row in table.itertuples(index=False):
        if row.composer:  # every pattern must compile; rows without composer need a note
            re.compile(row.composition), re.compile(row.movement)
        else:
            assert row.note


# ---- extraction and tokenization -----------------------------------------------------------------
def _midi_bytes(path, notes, bpm=120.0, tpq=480):
    score = make_score(notes, tpq=tpq)
    score.tempos[0] = Tempo(0, bpm)
    score.dump_midi(str(path))
    return path.read_bytes()


def test_extract_uses_ids_as_file_names(tmp_path):
    data = _midi_bytes(tmp_path / "a.mid", [(0, 480, 60, 80)])
    rel = 'Liszt,_Franz/2._Marcia:_Andante/"Quote".mid'  # characters Windows does not allow
    with zipfile.ZipFile(tmp_path / "pc.zip", "w") as z:
        z.writestr(pc.ZIP_ROOT + rel, data)
    sel = pd.DataFrame({"id": ["PianoCoRe_000123"], "performance_midi_path": [rel]})
    paths = pc.extract(tmp_path / "pc.zip", sel, tmp_path / "midi")
    assert paths.iloc[0].endswith("PianoCoRe_000123.mid") and (tmp_path / "midi" / "PianoCoRe_000123.mid").read_bytes() == data
    with pytest.raises(ValueError, match="unexpected id"):
        pc.extract(tmp_path / "pc.zip", sel.assign(id=["../evil"]), tmp_path / "midi")


def test_normalize_score_retimes_to_120_bpm_and_merges_tracks():
    score = Score(480)
    score.tempos.append(Tempo(0, 60.0))
    for pitches in ([60, 64], [48]):
        track = Track("x", 0, False)
        for i, p in enumerate(pitches):
            track.notes.append(Note(i * 480, 240, p, 70))  # one beat = 1 s at 60 BPM
        score.tracks.append(track)
    out = normalize_score(score)
    assert is_normalized(out) and len(out.tracks) == 1 and out.tempos[0].qpm == 120
    a, b = note_array(score), note_array(out)
    np.testing.assert_allclose(a["onset"], b["onset"])
    np.testing.assert_allclose(a["duration"], b["duration"])
    same = make_score([(0, 480, 60, 80)])
    assert normalize_score(same) is same


def test_build_cache_with_extra_columns_and_broken_file(tmp_path, tsd_config_path):
    rng = np.random.default_rng(0)
    good = tmp_path / "good.mid"
    _midi_bytes(good, random_notes(rng, seconds=10), bpm=60.0)  # gets re-timed to 120 BPM
    broken = tmp_path / "broken.mid"
    broken.write_bytes(b"not a midi file")
    selection = pd.DataFrame({
        "split": ["train", "train", "validation"], "id": ["PianoCoRe_1", "PianoCoRe_2", "PianoCoRe_3"],
        "composer_name": ["Frédéric Chopin"] * 3, "composition": ["Ballade_No.1"] * 3, "movement": ["", "", "x"],
        "performance_duration": [20.0, 20.0, 20.0], "capture_model": ["Aria-AMT", "ATEPP", "Transkun V2"],
        "work": ["w1", "w1", "w2"], "rank": [1, 2, 1]})
    table = pc.cache_table(selection, pd.Series([str(good), str(broken), str(good)]))
    cfg = load_config(tsd_config_path)
    summary = build_cache(table, cfg, tmp_path / "cache", workers=1, splits=("train", "validation"),
                          name="tsd_v1_test", columns=pc.CACHE_COLUMNS, normalize=True, skip_errors=True)
    assert summary["splits"]["train"]["pieces"] == 1 and summary["splits"]["train"]["failed"] == 1
    failed = pd.read_csv(tmp_path / "cache" / "tsd_v1_test" / "failed_train.csv")
    assert failed["path"].iloc[0].endswith("broken.mid")
    tokens, offsets, pieces = load_split(tmp_path / "cache" / "tsd_v1_test", "train")
    assert list(pieces.columns) == pc.CACHE_COLUMNS + ["n_tokens", "n_notes"]
    assert pieces["source"].iloc[0] == "Aria-AMT" and pieces["canonical_title"].iloc[0] == "Ballade No.1"
    assert offsets[-1] == len(tokens) > 0

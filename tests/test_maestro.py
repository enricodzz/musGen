import zipfile

import pandas as pd
import pytest

from musgen.data.maestro import OTHER, composer_classes, composer_slug, extract_midi


def toy_metadata():
    rows = [
        ("Frédéric Chopin", "train", 3000),
        ("Frédéric Chopin", "train", 2000),
        ("Johann Sebastian Bach", "train", 1000),
        ("Johann Sebastian Bach / Ferruccio Busoni", "train", 9000),
        ("Domenico Scarlatti", "train", 100),
        ("Alban Berg", "test", 5000),
    ]
    return pd.DataFrame(rows, columns=["canonical_composer", "split", "duration"])


def test_composer_classes_default_puts_arrangements_into_other():
    m = composer_classes(toy_metadata(), top_k=2)
    assert m["Frédéric Chopin"] == "Frédéric Chopin"
    assert m["Johann Sebastian Bach"] == "Johann Sebastian Bach"
    assert m["Johann Sebastian Bach / Ferruccio Busoni"] == OTHER
    assert m["Domenico Scarlatti"] == OTHER
    assert m["Alban Berg"] == OTHER  # only in test, so never a class


def test_composer_classes_first_name_policy():
    m = composer_classes(toy_metadata(), top_k=1, arrangements="first")
    # Bach now has 1000 + 9000 train seconds and beats Chopin's 5000
    assert m["Johann Sebastian Bach / Ferruccio Busoni"] == "Johann Sebastian Bach"
    assert m["Frédéric Chopin"] == OTHER


def test_composer_slug():
    assert composer_slug("Frédéric Chopin") == "CHOPIN"
    assert composer_slug("Ludwig van Beethoven") == "BEETHOVEN"
    assert composer_slug(OTHER) == OTHER


def test_extract_midi_skips_audio(tmp_path):
    zip_path = tmp_path / "m.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("maestro-v3.0.0/maestro-v3.0.0.csv", "a,b\n")
        z.writestr("maestro-v3.0.0/2004/x.midi", b"MThd")
        z.writestr("maestro-v3.0.0/2004/x.wav", b"RIFF")
    root = extract_midi(zip_path, tmp_path / "out")
    assert root == (tmp_path / "out" / "maestro-v3.0.0").resolve()
    assert (root / "2004" / "x.midi").exists()
    assert not (root / "2004" / "x.wav").exists()


@pytest.mark.parametrize("name", ["../evil.midi", "maestro/../../evil.midi", "C:/evil.midi"])
def test_extract_midi_rejects_unsafe_paths(tmp_path, name):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr(name, b"x")
    with pytest.raises(ValueError):
        extract_midi(zip_path, tmp_path / "out")

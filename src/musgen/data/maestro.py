"""MAESTRO v3: download, integrity check, MIDI-only extraction, metadata and composer classes."""

from __future__ import annotations

import hashlib
import shutil
import unicodedata
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd

MIDI_ZIP_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
MIDI_ZIP_SHA256 = "70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c"
FULL_ZIP_SHA256 = "6680fea5be2339ea15091a249fbd70e49551246ddbd5ca50f1b2352c08c95291"
CSV_NAME = "maestro-v3.0.0.csv"
SPLITS = ("train", "validation", "test")
OTHER = "OTHER"

_KEEP_SUFFIXES = (".midi", ".mid", ".csv", ".json")


def file_hash(path: str | Path, algorithm: str = "sha256", chunk_size: int = 1 << 20) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    return file_hash(path, "sha256", chunk_size)


def download(
    dest: str | Path,
    url: str = MIDI_ZIP_URL,
    expected_sha256: str | None = MIDI_ZIP_SHA256,
    algorithm: str = "sha256",
) -> Path:
    """Download ``url`` to ``dest`` and verify its checksum (``algorithm``: sha256 or md5).

    Skips the download if ``dest`` already exists with the expected hash.
    """
    dest = Path(dest)
    expected = expected_sha256
    if dest.exists() and (expected is None or file_hash(dest, algorithm) == expected):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)
    if expected is not None:
        got = file_hash(tmp, algorithm)
        if got != expected:
            tmp.unlink()
            raise ValueError(f"{algorithm.upper()} mismatch for {url}: expected {expected}, got {got}")
    tmp.replace(dest)
    return dest


def extract_midi(zip_path: str | Path, out_dir: str | Path) -> Path:
    """Extract only the MIDI files and the metadata (csv/json) from a MAESTRO zip.

    Works for the 56 MB MIDI-only archive as well as for the 101 GB full archive: the WAVs
    are skipped, so only ~85 MB are written. Files that already exist with the right size
    are not rewritten. Returns the dataset root, i.e. the folder that contains the CSV.
    """
    out_dir = Path(out_dir).resolve()
    root = None
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.lower().endswith(_KEEP_SUFFIXES):
                continue
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name:
                raise ValueError(f"unsafe path in zip: {name!r}")
            target = out_dir.joinpath(*rel.parts)
            if not target.resolve().is_relative_to(out_dir):
                raise ValueError(f"unsafe path in zip: {name!r}")
            if not (target.exists() and target.stat().st_size == info.file_size):
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            if rel.name == CSV_NAME:
                root = target.parent
    if root is None:
        raise FileNotFoundError(f"{CSV_NAME} not found in {zip_path}")
    return root


def load_metadata(root: str | Path) -> pd.DataFrame:
    """Read the MAESTRO CSV and add an absolute ``path`` column (checked for existence)."""
    root = Path(root)
    df = pd.read_csv(root / CSV_NAME)
    df["path"] = [str(root / p) for p in df["midi_filename"]]
    missing = [p for p in df["path"] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} MIDI files are missing, e.g. {missing[0]}")
    return df


def split_table(df: pd.DataFrame) -> pd.DataFrame:
    """Performances, hours and composers per split."""
    t = df.groupby("split").agg(
        performances=("midi_filename", "size"),
        hours=("duration", lambda x: x.sum() / 3600),
        composers=("canonical_composer", "nunique"),
        titles=("canonical_title", "nunique"),
    )
    return t.reindex([s for s in SPLITS if s in t.index]).round(1)


def composer_table(df: pd.DataFrame) -> pd.DataFrame:
    """Performances and hours per composer (all splits), with cumulative share of hours."""
    t = df.groupby("canonical_composer").agg(
        performances=("duration", "size"), hours=("duration", lambda x: x.sum() / 3600)
    )
    t = t.sort_values("hours", ascending=False)
    t["cum_share"] = t["hours"].cumsum() / t["hours"].sum()
    return t


def composer_classes(df: pd.DataFrame, top_k: int = 12, arrangements: str = "other") -> dict[str, str]:
    """Map every ``canonical_composer`` string to a class label.

    The classes are the ``top_k`` composers with the most hours in the *train* split;
    everything else becomes ``OTHER``. Arrangements such as
    ``"Johann Sebastian Bach / Ferruccio Busoni"`` mix two styles, so by default they go to
    ``OTHER``; ``arrangements="first"`` or ``"last"`` assigns them to the first or last name.
    """
    if arrangements not in ("other", "first", "last"):
        raise ValueError(f"arrangements must be 'other', 'first' or 'last', got {arrangements!r}")

    def base(name: str) -> str:
        if " / " not in name:
            return name
        if arrangements == "first":
            return name.split(" / ")[0]
        if arrangements == "last":
            return name.split(" / ")[-1]
        return OTHER

    train = df[df["split"] == "train"]
    hours = train.groupby(train["canonical_composer"].map(base))["duration"].sum()
    hours = hours.drop(OTHER, errors="ignore").sort_values(ascending=False)
    top = set(hours.index[:top_k])
    mapping = {}
    for name in df["canonical_composer"].unique():
        b = base(name)
        mapping[name] = b if b in top else OTHER
    return mapping


def composer_slug(name: str) -> str:
    """Short ASCII token name for a composer class, e.g. 'Frédéric Chopin' -> 'CHOPIN'."""
    if name == OTHER:
        return OTHER
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return ascii_name.split()[-1].upper()

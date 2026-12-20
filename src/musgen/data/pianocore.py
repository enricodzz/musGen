"""PianoCoRe as extra training data: download, MAESTRO-safe selection, MIDI extraction.

PianoCoRe 1.0 (Zenodo record 19186016, CC BY-NC-SA 4.0) collects about 250,000 piano
performances. Apart from the ASAP rows, which are MAESTRO performances and are dropped here,
every performance is an audio transcription (Aria-AMT, Transkun V2, ByteDance, ATEPP). Popular
works appear hundreds of times, so the selection keeps at most ``max_per_work`` performances per
work, the ones with the best quality score first.

Every work that MAESTRO holds out for validation or test is excluded in all its performances,
so that MAESTRO's held-out numbers stay honest. Catalogue numbers (Op., BWV, D., K., S., Hob.,
...) resolve most titles; a curated table covers the rest (titles without numbers, other
catalogues, MAESTRO typos). Every held-out title must be covered by one of the two, otherwise the
selection stops, so a new dataset version cannot silently leak test works into training.
"""

from __future__ import annotations

import json
import re
import shutil
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd

from .maestro import download as _download

RECORD_URL = "https://zenodo.org/api/records/19186016/files/{name}/content"
FILES = {  # file name -> MD5, as published by Zenodo
    "metadata.csv": "873f55178fc7343bcadcc1ef97305b93",
    "composers.csv": "1399b8af8ffa633a4f476ed1decb6626",
    "PianoCoRe-1.0-raw-midi.zip": "9d90bbd6d7af132ca1e71f0f1672040a",
}
ZIP_NAME = "PianoCoRe-1.0-raw-midi.zip"
ZIP_ROOT = "PianoCoRe/raw/"
META_COLUMNS = ["id", "composer", "composition", "movement", "split", "tier_b", "performance_dataset",
                "performance_midi_path", "performance_duration", "performance_note_count", "is_transcription",
                "capture_model", "quality_label", "prob_high_quality"]
ALIASES = {"Aleksandr Scriabin": "Alexander Scriabin", "Nikolay Medtner": "Nikolai Medtner"}
CACHE_COLUMNS = ["midi_filename", "canonical_composer", "canonical_title", "year", "duration", "source", "work", "rank"]
CONFIG_KEYS = {"name", "quality_labels", "exclude_datasets", "exclude_maestro_splits", "heldout_table",
               "max_per_work", "validation_per_work"}
_ID = re.compile(r"^PianoCoRe_\d+$")


def load_config(path: str | Path) -> dict:
    """A selection config (``configs/data/*.json``); ``heldout_table`` is resolved next to it."""
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    missing = CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    cfg["heldout_table"] = str(path.parent / cfg["heldout_table"])
    return cfg


def download(name: str, out_dir: str | Path) -> Path:
    """Download one file of the Zenodo record into ``out_dir`` and check its MD5 (skipped if present)."""
    return _download(Path(out_dir) / name, RECORD_URL.format(name=name), FILES[name], algorithm="md5")


# ---- names and text ---------------------------------------------------------------------------
_PUNCT = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                        "\u201e": '"', "\u00df": "ss"})


def fold(text) -> str:
    """ASCII, lower case, '_' as space, single spaces: the form all matching works on."""
    t = str(text).translate(_PUNCT)
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower().replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def composer_name(pianocore_name: str) -> str:
    """'Chopin,_Frédéric' -> 'Frédéric Chopin' (MAESTRO spelling, with a few aliases)."""
    last, _, first = str(pianocore_name).partition(",_")
    name = f"{first} {last}".replace("_", " ").strip()
    return ALIASES.get(name, name)


def load_metadata(path: str | Path) -> pd.DataFrame:
    """The columns we need from ``metadata.csv`` plus ``work`` (composer|composition|movement)."""
    df = pd.read_csv(path, usecols=META_COLUMNS, low_memory=False)
    df["movement"] = df["movement"].fillna("")
    df["work"] = df["composer"] + "|" + df["composition"] + "|" + df["movement"]
    df["composer_name"] = df["composer"].map(composer_name)
    return df


# ---- catalogue numbers ------------------------------------------------------------------------
_END = r"(?!\d)(?!\s*[-\u2013]\s*\d)"  # a whole number, not the start of a range such as "BWV 846-869"
_PATTERNS = [
    ("op", r"\bop(?:us)?\.?\s*(\d+)(?!\d)[a-z]?(?:[\s,]*(?:no|nr)\.?\s*(\d+)|\s*/\s*(\d+))?"),
    ("bwv", r"\bbwv\.?\s*(\d+)" + _END),
    ("d", r"\bd\.?\s*(\d{2,3})" + _END),
    ("k", r"\bkv?\.?\s*(\d+)" + _END),
    ("s", r"\bs\.?\s*(\d{2,3})(?:\s*/\s*(\d+))?" + _END),
    ("hob", r"\bhob\.?\s*([xvi]+)\s*[:/]\s*(\d+)"),
    ("woo", r"\bwoo\.?\s*(\d+)" + _END),
    ("l", r"\bl\.?\s*(\d{2,3})" + _END),
]


def catalogue_keys(text: str) -> set[tuple[str, ...]]:
    """Catalogue numbers in a title, e.g. 'Op. 27 No. 1' -> ('op', '27', '1'), 'BWV 877' -> ('bwv', '877')."""
    t = fold(text)
    keys = set()
    for kind, pattern in _PATTERNS:
        for m in re.finditer(pattern, t):
            keys.add((kind, *[str(int(g)) if g.isdigit() else g for g in m.groups() if g]))
    return keys


def movement_number(movement: str) -> str | None:
    """'2._Prelude' -> '2', 'No.11_in_A_minor' -> '11', 'Nocturne_No.2_in_E_flat' -> '2'."""
    t = fold(movement)
    m = re.match(r"(\d+)\s*\.", t) or re.match(r"no\.?\s*(\d+)\b", t) or re.search(r"\bno\.?\s*(\d+)\b", t)
    return str(int(m.group(1))) if m else None


def composition_number(composition: str) -> str | None:
    """The first 'No. n' of a composition title, e.g. 'Hungarian_Rhapsody_No.2,_S.244' -> '2'."""
    m = re.search(r"\bno\.?\s*(\d+)\b", fold(composition))
    return str(int(m.group(1))) if m else None


def work_keys(composition: str, movement: str) -> tuple[set, set]:
    """(base keys, expanded keys) of a PianoCoRe work.

    A key without its own number ('S.244', 'Op.27') is expanded with the work's 'No.' numbers, so
    'Hungarian_Rhapsody_No.2,_S.244' also answers to ('s', '244', '2').
    """
    base = catalogue_keys(composition) | catalogue_keys(movement)
    numbers = {n for n in (composition_number(composition), movement_number(movement)) if n}
    expanded = set(base)
    for key in base:
        if len(key) == 2:
            expanded |= {(*key, n) for n in numbers}
    return base, expanded


# ---- MAESTRO held-out works -------------------------------------------------------------------
def _work_table(meta: pd.DataFrame) -> pd.DataFrame:
    works = meta.drop_duplicates("work")[["work", "composer", "composer_name", "composition", "movement"]].copy()
    keys = [work_keys(c, m) for c, m in zip(works["composition"], works["movement"])]
    works["base"] = [k[0] for k in keys]
    works["expanded"] = [k[1] for k in keys]
    works["text_composition"] = works["composition"].map(fold)
    works["text_movement"] = works["movement"].map(fold)
    return works.reset_index(drop=True)


def _opus_fallback(key: tuple, cand: pd.DataFrame) -> set[str]:
    """All works of an opus, when its pieces are numbered differently from MAESTRO's title.

    Chopin's nocturnes, for example, carry their overall number ('Op.27' / 'Nocturne No.7'),
    so 'Op. 27 No. 1' matches no single work and the whole opus is excluded. If the opus is
    numbered 1..n within itself, a missing number just means PianoCoRe lacks that piece.
    """
    opus = {w for w, b in zip(cand["work"], cand["base"]) if key[:2] in b}
    subs = {int(k[2]) for e in cand["expanded"] for k in e
            if len(k) == 3 and k[:2] == key[:2] and k[2].isdigit()}
    return opus if subs and max(subs) > len(subs) else set()


def _with_complete(hits: set[str], works: pd.DataFrame) -> set[str]:
    """Add complete performances ('composer|composition|' without movement) of every hit work."""
    complete = {w.rsplit("|", 1)[0] + "|" for w in hits}
    return hits | (complete & set(works["work"]))


def heldout_works(meta: pd.DataFrame, maestro: pd.DataFrame, curated: pd.DataFrame,
                  splits=("validation", "test")) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """PianoCoRe works that MAESTRO uses in ``splits``.

    Returns ``(matches, uncovered)``: one row per (MAESTRO title, PianoCoRe work, rule), and the
    held-out (composer, title) pairs that neither catalogue numbers nor ``curated`` resolve.
    ``curated`` has the columns maestro_title, composer (PianoCoRe spelling, empty = not in
    PianoCoRe), composition and movement (regular expressions on :func:`fold` text, empty
    movement = all movements).
    """
    works = _work_table(meta)
    by_name = {fold(n): n for n in works["composer_name"].unique()}
    held = maestro[maestro["split"].isin(splits)][["canonical_composer", "canonical_title"]].drop_duplicates()
    curated = curated.fillna("")
    curated_titles = set(curated["maestro_title"])

    rows, uncovered = [], []
    for composer, title in held.itertuples(index=False):
        names = [by_name[fold(n)] for n in composer.split(" / ") if fold(n) in by_name]
        cand = works[works["composer_name"].isin(names)]
        hits, rule = set(), ""
        for key in catalogue_keys(title):
            exact = {w for w, e in zip(cand["work"], cand["expanded"]) if key in e}
            if exact:
                hits |= exact
                rule = "Nummer"
            elif len(key) == 3 and key[0] != "hob":
                opus = _opus_fallback(key, cand)
                if opus:
                    hits |= opus
                    rule = rule or "ganzes Opus"
        if hits:
            rows += [(composer, title, w, rule) for w in sorted(_with_complete(hits, works))]
        if title in curated_titles:
            for c in curated[curated["maestro_title"] == title].itertuples(index=False):
                if not c.composer:
                    continue
                composition, movement = re.compile(c.composition), re.compile(c.movement)
                mask = [w == c.composer and bool(composition.search(tc)) and bool(movement.search(tm))
                        for w, tc, tm in zip(works["composer"], works["text_composition"], works["text_movement"])]
                found = _with_complete(set(works.loc[mask, "work"]), works)
                if not found:
                    raise ValueError(f"curated row matches nothing: {title!r} -> {c.composer} / {c.composition!r}")
                rows += [(composer, title, w, "Tabelle") for w in sorted(found)]
        elif not hits:
            uncovered.append((composer, title))
    matches = pd.DataFrame(rows, columns=["maestro_composer", "maestro_title", "work", "rule"])
    return matches.drop_duplicates(["maestro_title", "work"]), uncovered


# ---- selection and extraction -----------------------------------------------------------------
def select(meta: pd.DataFrame, cfg: dict, excluded_works: set[str]) -> pd.DataFrame:
    """Training and validation performances according to a selection config.

    Train: PianoCoRe's train split, at most ``max_per_work`` performances per work. Validation:
    PianoCoRe's test split, ``validation_per_work`` per work. Within a work the order is by
    ``prob_high_quality`` (ties by id), stored as ``rank`` so training can use fewer later.
    """
    pool = meta[meta["quality_label"].isin(cfg["quality_labels"])
                & ~meta["performance_dataset"].isin(cfg["exclude_datasets"])
                & ~meta["work"].isin(excluded_works)]
    if cfg.get("tier_b", True):
        pool = pool[pool["tier_b"]]
    pool = pool.sort_values(["work", "prob_high_quality", "id"], ascending=[True, False, True]).copy()
    pool["rank"] = pool.groupby("work").cumcount() + 1
    train = pool[(pool["split"] == "train") & (pool["rank"] <= cfg["max_per_work"])].assign(split="train")
    val = pool[(pool["split"] == "test") & (pool["rank"] <= cfg["validation_per_work"])].assign(split="validation")
    return pd.concat([train, val], ignore_index=True)


def build_selection(data_dir: str | Path, maestro_csv: str | Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download ``metadata.csv`` if needed, find MAESTRO's held-out works and select.

    Returns ``(selection, held-out matches)``. Stops if a held-out title is not covered.
    """
    meta = load_metadata(download("metadata.csv", data_dir))
    maestro = pd.read_csv(maestro_csv)
    curated = pd.read_csv(cfg["heldout_table"], dtype=str, keep_default_na=False)
    matches, uncovered = heldout_works(meta, maestro, curated, splits=tuple(cfg["exclude_maestro_splits"]))
    if uncovered:
        raise ValueError(f"{len(uncovered)} MAESTRO held-out titles are not covered, e.g. {uncovered[:3]}; "
                         f"add them to {cfg['heldout_table']}")
    return select(meta, cfg, set(matches["work"])), matches


def extract(zip_path: str | Path, selection: pd.DataFrame, out_dir: str | Path) -> pd.Series:
    """Write every selected performance to ``<out_dir>/<id>.mid`` and return the paths.

    The ids are safe file names; the original paths contain characters Windows does not allow
    (``:``, ``"``). Files that already exist with the right size are not rewritten.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with zipfile.ZipFile(zip_path) as z:
        for pid, rel in zip(selection["id"], selection["performance_midi_path"]):
            if not _ID.match(pid):
                raise ValueError(f"unexpected id {pid!r}")
            info = z.getinfo(ZIP_ROOT + rel)
            target = out_dir / f"{pid}.mid"
            if not (target.exists() and target.stat().st_size == info.file_size):
                with z.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            paths.append(str(target))
    return pd.Series(paths, index=selection.index)


def cache_table(selection: pd.DataFrame, paths: pd.Series) -> pd.DataFrame:
    """Selection in the column layout the token cache expects (MAESTRO names plus extras)."""
    title = selection["composition"] + [f" / {m}" if m else "" for m in selection["movement"]]
    return pd.DataFrame({
        "split": selection["split"],
        "path": paths,
        "midi_filename": selection["id"] + ".mid",
        "canonical_composer": selection["composer_name"],
        "canonical_title": title.str.replace("_", " "),
        "year": pd.NA,
        "duration": selection["performance_duration"],
        "source": selection["capture_model"],
        "work": selection["work"],
        "rank": selection["rank"],
    })

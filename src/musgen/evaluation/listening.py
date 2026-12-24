"""Blind listening test: samples from several models and settings, rated 1-5 by ear.

One folder per test (e.g. on Google Drive) holds everything, so a test can be paused and resumed:

- ``plan.csv``: one row per sample. ``id`` (p001 … in listening order), ``model``, ``setting``,
  ``composer`` (for information), ``condition`` (composer handed to the model, empty = none),
  ``prompt`` (id of a real opening the model continues, empty = free), ``seed`` and ``quelle``
  (follow-up rounds: the real opening of an ``echt`` row, the earlier id of a ``wiederholung``).
- ``prompts.json``: the openings (tokens, composer, title) used by settings with a prompt.
- ``proben/<id>.mid`` and ``proben/<id>.mp3``: the samples, silence before the first note removed.
- ``merkmale.csv``: note statistics of the generated part of every sample.
- ``bewertungen.csv``: ``id, bewertung, kommentar, zeit``; the last entry per id counts.

A follow-up round lives in a subfolder with the same files, plus ``echt.json`` (real openings
heard blind as a yardstick) and ``geschmack.json`` (the taste score that picks among candidates).
"""

from __future__ import annotations

import html
import itertools
import json
import math
import re
import shutil
import subprocess
import time
import traceback
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..tokenization.cache import load_split
from ..training.data import PITCH, TIMESHIFT, TokenInfo
from .metrics import FEATURES, compare_features, excerpt_features, feature_table, lead_in
from .sets import model_excerpts

RATINGS = {1: "gefällt mir nicht", 2: "eher nicht", 3: "geht so", 4: "gefällt mir", 5: "sehr schön"}
PLAN, PROMPTS, FEATURES_FILE, RATINGS_FILE, SAMPLES = "plan.csv", "prompts.json", "merkmale.csv", "bewertungen.csv", "proben"
ANCHORS, TASTE = "echt.json", "geschmack.json"
REAL, REPEAT = "echt", "wiederholung"  # model and setting of real openings; setting of samples heard again
SAMPLE_FEATURES = {**FEATURES, "lead_in": "Stille am Anfang (s)", "seconds": "Länge (s)"}


# ---- prompts ---------------------------------------------------------------------------------
def opening(ids, info: TokenInfo, seconds: float) -> list[int]:
    """Tokens of the first ``seconds`` of a piece: everything before the TimeShift that passes them."""
    ids = np.asarray(ids, dtype=np.int64)
    ticks = np.cumsum(info.timeshift_ticks[ids])
    over = np.flatnonzero((info.kind[ids] == TIMESHIFT) & (ticks * info.sec_per_tick > seconds))
    return ids[: int(over[0]) if len(over) else len(ids)].tolist()


def pick_prompts(cache_dir, info: TokenInfo, composers: dict[str, str], per_composer: int, seconds: float,
                 seed: int = 0, min_notes: int = 12, exclude=()) -> dict[str, dict]:
    """Openings of different test pieces, ``per_composer`` for every composer.

    ``composers`` maps a short name (as in the plan) to the full name in the cache's
    ``canonical_composer`` column. Openings with fewer than ``min_notes`` notes are skipped, so
    are titles in ``exclude`` and titles already picked (the test split holds some pieces twice).
    Returns {prompt id: {"composer", "title", "tokens"}}.
    """
    tokens, offsets, pieces = load_split(cache_dir, "test")
    rng = np.random.default_rng(seed)
    taken = set(exclude)
    prompts = {}
    for short, label in composers.items():
        found = 0
        for p in rng.permutation(np.flatnonzero((pieces["canonical_composer"] == label).to_numpy())):
            title = str(pieces.loc[p, "canonical_title"])
            if title in taken:
                continue
            ids = opening(tokens[int(offsets[p]):int(offsets[p + 1])], info, seconds)
            if (info.kind[np.asarray(ids, dtype=np.int64)] == PITCH).sum() < min_notes:
                continue
            found += 1
            taken.add(title)
            prompts[f"{short.lower()}_{found}"] = {"composer": short, "title": title, "tokens": [int(t) for t in ids]}
            if found == per_composer:
                break
        if found < per_composer:
            raise ValueError(f"only {found} usable test pieces for {label!r}")
    return prompts


def pick_anchors(cache_dir, info: TokenInfo, composers: dict[str, str], per_composer: int, seconds: float,
                 exclude=(), seed: int = 1) -> dict[str, dict]:
    """Real openings of ``seconds`` (other test pieces than ``exclude``), heard blind among the samples."""
    picked = pick_prompts(cache_dir, info, composers, per_composer, seconds, seed=seed, exclude=exclude)
    return {f"{REAL}_{pid}": p for pid, p in picked.items()}


def reference_openings(cache_dir, info: TokenInfo, seconds: float, split: str = "test",
                       min_notes: int = 12) -> pd.DataFrame:
    """Note statistics of the first ``seconds`` of every piece of a split: real music as a yardstick."""
    tokens, offsets, _ = load_split(cache_dir, split)
    heads = [opening(tokens[int(offsets[p]):int(offsets[p + 1])], info, seconds) for p in range(len(offsets) - 1)]
    return feature_table([h for h in heads if (info.kind[np.asarray(h, dtype=np.int64)] == PITCH).sum() >= min_notes],
                         info)


# ---- plan --------------------------------------------------------------------------------------
def make_plan(models: dict[str, bool], settings: dict[str, dict], composers: list[str], per_setting: int,
              prompts: dict[str, dict] | None = None, seed: int = 0, blind: bool = True, first_seed: int = 0,
              extra: list[dict] | None = None, prefix: str = "p") -> pd.DataFrame:
    """One row per sample.

    ``models`` maps a run name to whether it knows composers (False: no condition, e.g. the
    baseline). Within every model and setting the composers take turns. Settings with
    ``"prompt": True`` continue the composer's openings in turn, the same ones for every model;
    settings with ``"nur_bedingt": True`` skip models without composers. ``extra`` rows (see
    :func:`extra_rows`) join the generated ones. With ``blind`` the rows are shuffled; the ids
    ``prefix``001 … follow the listening order. A follow-up round needs another ``first_seed``,
    or it would generate the same pieces again.
    """
    by_composer: dict[str, list[str]] = {}
    for pid, p in (prompts or {}).items():
        by_composer.setdefault(p["composer"], []).append(pid)
    rows = []
    for model, conditional in models.items():
        for s, (setting, cfg) in enumerate(settings.items()):
            if cfg.get("nur_bedingt") and not conditional:
                continue
            for i in range(per_setting):
                composer = composers[i % len(composers)]
                prompt = ""
                if cfg.get("prompt"):
                    choices = by_composer.get(composer)
                    if not choices:
                        raise ValueError(f"setting {setting!r} needs prompts for {composer!r}")
                    prompt = choices[(i // len(composers)) % len(choices)]
                rows.append({"model": model, "setting": setting,
                             "composer": composer if (conditional or prompt) else "",
                             "condition": composer if conditional else "", "prompt": prompt,
                             "seed": first_seed + 1000 * s + i, "quelle": ""})
    plan = pd.DataFrame(rows + [dict(r) for r in (extra or [])])
    if blind:
        plan = plan.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    plan.insert(0, "id", [f"{prefix}{i + 1:03d}" for i in range(len(plan))])
    return plan


def load_or_make_plan(folder, make) -> tuple[pd.DataFrame, bool]:
    """The plan of a test folder, made with ``make()`` the first time. Returns (plan, new)."""
    path = Path(folder) / PLAN
    if path.exists():
        return pd.read_csv(path, dtype=str, keep_default_na=False).astype({"seed": int}), False
    plan = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(path, index=False)
    return plan, True


def pick_repeats(plan: pd.DataFrame, ratings: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Up to ``n`` rated samples to hear again without knowing it: a third each rated 4-5, 3 and
    1-2 (topped up from the rest). Only free pieces, a continuation would give itself away."""
    df = rated(plan, ratings)
    df = df[df["prompt"] == ""]
    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for i, band in enumerate((df["bewertung"] >= 4, df["bewertung"] == 3, df["bewertung"] <= 2)):
        ids = df.loc[band, "id"].to_numpy()
        picked += [str(x) for x in rng.choice(ids, min(n // 3 + (i < n % 3), len(ids)), replace=False)]
    rest = df.loc[~df["id"].isin(picked), "id"].to_numpy()
    picked += [str(x) for x in rng.choice(rest, min(max(n - len(picked), 0), len(rest)), replace=False)]
    return plan.set_index("id").loc[picked].reset_index()


def extra_rows(anchors: dict | None = None, repeats: pd.DataFrame | None = None) -> list[dict]:
    """Plan rows for real openings (model and setting ``echt``) and for samples of an earlier
    round heard again (setting ``wiederholung``, ``quelle`` = their earlier id)."""
    rows = [{"model": REAL, "setting": REAL, "composer": a["composer"], "condition": "", "prompt": "", "seed": 0,
             "quelle": aid} for aid, a in (anchors or {}).items()]
    for r in ([] if repeats is None else repeats.to_dict("records")):
        rows.append({"model": r["model"], "setting": REPEAT, "composer": r["composer"], "condition": r["condition"],
                     "prompt": r["prompt"], "seed": int(r["seed"]), "quelle": r["id"]})
    return rows


# ---- samples -----------------------------------------------------------------------------------
def trim_lead(tokens: list[int], info: TokenInfo) -> tuple[list[int], float]:
    """Drop the time shifts before the first note; returns the tokens and the dropped seconds."""
    i, ticks = 0, 0
    while i < len(tokens) and info.kind[tokens[i]] == TIMESHIFT:
        ticks += int(info.ticks[tokens[i]])
        i += 1
    return list(tokens[i:]), ticks * info.sec_per_tick


def make_sample(gen, row, settings: dict, prompts: dict, seconds: float, max_silence: float | None, taste=None):
    """Generate one sample of the plan. Returns (all tokens, number of prompt tokens).

    Settings with ``"auswahl": n`` generate n candidates and keep the one ``taste`` (e.g. a
    :class:`TasteScore`) scores best from its note statistics.
    """
    cfg = settings[row["setting"]]
    condition = {"composer": row["condition"]} if row["condition"] else None
    prompt = prompts[row["prompt"]]["tokens"] if row["prompt"] else None
    n_prompt = len(prompt or [])

    def one(seed):
        tokens, _ = gen.piece(condition, seconds=seconds, temperature=cfg["temperature"], top_p=cfg["top_p"],
                              cfg_scale=cfg["cfg"] if condition else 1.0, seed=seed, prompt=prompt,
                              max_silence=max_silence)
        return tokens

    n = int(cfg.get("auswahl", 1))
    if n <= 1:
        return one(int(row["seed"])), n_prompt
    if taste is None:
        raise ValueError(f"setting {row['setting']!r} picks among candidates: pass taste=")
    candidates = [one(int(row["seed"]) + 100_000 * j) for j in range(n)]
    table = pd.DataFrame([sample_features(t, n_prompt, gen.info) for t in candidates])
    scores = np.nan_to_num(np.asarray(taste.score(table), dtype=float), nan=-np.inf)
    return candidates[int(np.argmax(scores))], n_prompt


def sample_features(tokens: list[int], n_prompt: int, info: TokenInfo) -> dict:
    """Note statistics of the generated part, its length, silence before its first note (free
    pieces only) and the second at which the model takes over in the trimmed audio."""
    music = [t for t in tokens if t < info.size]
    generated = music[n_prompt:]
    seconds = float(info.timeshift_ticks[np.asarray(generated, dtype=np.int64)].sum() * info.sec_per_tick)
    _, lead = trim_lead(music, info)
    start = float(info.timeshift_ticks[np.asarray(music[:n_prompt], dtype=np.int64)].sum() * info.sec_per_tick)
    return {**excerpt_features(generated, info), "lead_in": float("nan") if n_prompt else lead_in(generated, info),
            "seconds": seconds, "model_from": max(start - lead, 0.0) if n_prompt else 0.0}


def _copy_sample(source, folder, source_id: str, sample_id: str) -> None:
    for suffix in (".mid", ".mp3", ".wav"):
        src = Path(source) / SAMPLES / f"{source_id}{suffix}"
        if src.exists():
            shutil.copyfile(src, Path(folder) / SAMPLES / f"{sample_id}{suffix}")


def generate_all(gens: dict, plan: pd.DataFrame, settings: dict, prompts: dict, folder, seconds: float,
                 max_silence: float | None, soundfont, log=print, anchors: dict | None = None, earlier=None,
                 taste=None) -> pd.DataFrame:
    """Generate, save and render every sample of the plan that is still missing. Returns the features.

    ``echt`` rows play the real opening ``anchors[quelle]``; ``wiederholung`` rows copy sample
    ``quelle`` and its features from the folder of the ``earlier`` round. ``taste`` scores the
    candidates of settings with ``auswahl``.
    """
    from ..audio import render_audio

    folder = Path(folder)
    (folder / SAMPLES).mkdir(parents=True, exist_ok=True)
    path = folder / FEATURES_FILE
    done = pd.read_csv(path, dtype={"id": str}) if path.exists() else pd.DataFrame(columns=["id"])
    rows = done.to_dict("records")
    have = set(done["id"])
    copied, real = plan["setting"] == REPEAT, plan["model"] == REAL
    todo = plan[~plan["id"].isin(have) & (plan["model"].isin(list(gens)) | copied | real)]
    skipped = sorted(set(plan.loc[~copied & ~real, "model"]) - set(gens))
    if skipped:
        log(f"Übersprungen (Modell nicht geladen): {', '.join(skipped)}")
    if real[todo.index].any() and not gens:
        raise ValueError("real openings need a loaded model for its tokenizer")
    earlier_features = None
    started = time.time()
    for n, row in enumerate(todo.to_dict("records"), start=1):
        if row["setting"] == REPEAT:
            if earlier_features is None:
                earlier_features = pd.read_csv(Path(earlier) / FEATURES_FILE, dtype={"id": str}).set_index("id")
            _copy_sample(earlier, folder, row["quelle"], row["id"])
            rows.append({"id": row["id"], **earlier_features.loc[row["quelle"]].to_dict()})
        else:
            if row["model"] == REAL:
                gen = next(iter(gens.values()))  # all models share the tokenizer
                tokens, n_prompt = [int(t) for t in anchors[row["quelle"]]["tokens"]], 0
            else:
                gen = gens[row["model"]]
                tokens, n_prompt = make_sample(gen, row, settings, prompts, seconds, max_silence, taste)
            trimmed, _ = trim_lead([t for t in tokens if t < gen.info.size], gen.info)
            midi = folder / SAMPLES / f"{row['id']}.mid"
            gen.to_score(trimmed).dump_midi(str(midi))
            render_audio(midi, midi.with_suffix(".mp3"), soundfont)
            rows.append({"id": row["id"], **sample_features(tokens, n_prompt, gen.info)})
        pd.DataFrame(rows).to_csv(path, index=False)
        if n % 10 == 0 or n == len(todo):
            minutes = (time.time() - started) / 60
            log(f"{n}/{len(todo)} Proben fertig ({minutes:.1f} min, noch etwa {minutes / n * (len(todo) - n):.0f} min)")
    return pd.DataFrame(rows)


def audio_path(folder, sample_id: str) -> Path | None:
    for suffix in (".mp3", ".wav"):
        path = Path(folder) / SAMPLES / f"{sample_id}{suffix}"
        if path.exists():
            return path
    return None


# ---- ratings -----------------------------------------------------------------------------------
def load_ratings(folder) -> pd.DataFrame:
    """The last rating per sample: columns id, bewertung, kommentar, zeit."""
    path = Path(folder) / RATINGS_FILE
    if not path.exists():
        return pd.DataFrame(columns=["id", "bewertung", "kommentar", "zeit"])
    table = pd.read_csv(path, dtype={"id": str, "kommentar": str}, keep_default_na=False)
    return table.drop_duplicates("id", keep="last").reset_index(drop=True)


def save_rating(folder, sample_id: str, rating: int, comment: str = "") -> None:
    if rating not in RATINGS:
        raise ValueError(f"rating must be one of {list(RATINGS)}")
    path = Path(folder) / RATINGS_FILE
    row = pd.DataFrame([{"id": sample_id, "bewertung": int(rating), "kommentar": comment.strip(),
                         "zeit": time.strftime("%Y-%m-%d %H:%M:%S")}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


class RatingSession:
    """Walks through the plan: the first unrated sample, rate, skip, back."""

    def __init__(self, folder, plan: pd.DataFrame):
        self.folder = Path(folder)
        self.plan = plan.reset_index(drop=True)
        rated = self.rated()
        self.position = next((i for i, sid in enumerate(self.plan["id"]) if sid not in rated), len(self.plan))

    def rated(self) -> dict[str, tuple[int, str]]:
        table = load_ratings(self.folder)
        return {sid: (int(r), c) for sid, r, c in zip(table["id"], table["bewertung"], table["kommentar"])}

    def current(self) -> dict | None:
        return self.plan.iloc[self.position].to_dict() if self.position < len(self.plan) else None

    def progress(self) -> tuple[int, int]:
        rated = self.rated()
        return sum(sid in rated for sid in self.plan["id"]), len(self.plan)

    def _next_unrated(self, after: int) -> int:
        rated = self.rated()
        n = len(self.plan)
        for step in range(1, n + 1):
            i = (after + step) % n
            if self.plan["id"].iloc[i] not in rated:
                return i
        return n  # all rated

    def rate(self, rating: int, comment: str = "") -> None:
        row = self.current()
        if row is None:
            return
        save_rating(self.folder, row["id"], rating, comment)
        self.position = self._next_unrated(self.position)

    def skip(self) -> None:
        """On to the next unrated sample (skipped ones come back later); when all are rated, the next one."""
        if not len(self.plan):
            return
        nxt = self._next_unrated(self.position if self.position < len(self.plan) else -1)
        if nxt == self.position or nxt == len(self.plan):
            nxt = (self.position + 1) % len(self.plan) if self.position < len(self.plan) else 0
        self.position = nxt

    def back(self) -> None:
        if len(self.plan):
            self.position = (self.position - 1) % len(self.plan) if self.position < len(self.plan) else len(self.plan) - 1


def _model_from(features: pd.DataFrame | None) -> dict:
    return dict(zip(features["id"], features["model_from"])) if features is not None and len(features) else {}


def _describe(session: RatingSession, row: dict, model_from: dict, blind: bool) -> list[str]:
    """Lines above the player: position, prompt note, (not blind) model and setting, earlier rating."""
    done, total = session.progress()
    lines = [f"Probe {session.position + 1} von {total} · bewertet: {done} · Datei {row['id']}"]
    if row["prompt"]:
        lines.append(f"Fortsetzung: die ersten {model_from.get(row['id'], 0):.0f} s sind echt (MAESTRO), "
                     "danach spielt das Modell. Bewerte vor allem, wie es weitergeht.")
    if not blind:
        lines.append(f"Modell: {row['model']} · Einstellung: {row['setting']} · Komponist: {row['composer'] or '–'}")
    rated = session.rated().get(row["id"])
    if rated:
        lines.append(f"Schon bewertet mit {rated[0]} ({RATINGS[rated[0]]}).")
    return lines


ANSWER = re.compile(r"^([1-5])(?![0-9])[\s.,:;!-]*(.*)$")


def rate_by_typing(folder, plan: pd.DataFrame, features: pd.DataFrame | None = None, blind: bool = True,
                   autoplay: bool = True, ask=None) -> RatingSession:
    """Rating without widgets: type into the input box under the player and press Enter.

    ``4`` or ``4 schöner Anfang`` rates (comment optional), Enter alone skips, ``z`` goes back to the
    previous sample, ``q`` stops. Every rating is saved at once; running it again resumes.
    """
    from IPython.display import Audio, clear_output, display

    ask = ask or input
    session = RatingSession(folder, plan)
    model_from = _model_from(features)
    prompt = "1-5 und Enter (Kommentar dahinter möglich) · nur Enter = überspringen · z = zurück · q = Ende: "
    note = ""
    while True:
        clear_output(wait=True)
        row = session.current()
        if row is None:
            print(f"Fertig: alle {len(session.plan)} Proben bewertet. Weiter mit der Auswertung unten.")
            return session
        print("\n".join(_describe(session, row, model_from, blind)))
        if note:
            print(note)
            note = ""
        path = audio_path(folder, row["id"])
        if path is None:
            print(f"Audiodatei fehlt für {row['id']}: erst die Proben erzeugen.")
        else:
            display(Audio(filename=str(path), autoplay=autoplay))
        try:
            answer = str(ask(prompt)).strip()
        except (EOFError, KeyboardInterrupt):
            print("Gestoppt. Alle Bewertungen bis hier sind gespeichert.")
            return session
        match = ANSWER.match(answer)
        if answer.lower() == "q":
            done, total = session.progress()
            print(f"Pause: {done} von {total} bewertet und gespeichert. Zelle später einfach neu starten.")
            return session
        if answer.lower() == "z":
            session.back()
        elif not answer:
            session.skip()
        elif match:
            session.rate(int(match.group(1)), match.group(2))
        else:
            note = f"„{answer}“ verstehe ich nicht: bitte eine Zahl von 1 bis 5 eingeben."


def rating_ui(folder, plan: pd.DataFrame, features: pd.DataFrame | None = None, blind: bool = True,
              autoplay: bool = True) -> RatingSession:
    """Player with rating buttons (ipywidgets). Every click is saved at once; errors show below.

    In some Colab environments widget clicks never reach Python; :func:`rate_by_typing` always works.
    """
    import ipywidgets as w
    from IPython.display import Audio, display

    try:  # Colab: the standard widget manager also handles ipywidgets 8
        from google.colab import output

        output.enable_custom_widget_manager()
    except Exception:
        pass
    session = RatingSession(folder, plan)
    model_from = _model_from(features)
    header, player, log = w.HTML(), w.Output(), w.Output()
    comment = w.Text(placeholder="Kommentar (optional, z. B. 'schöner Anfang, dann wirr')",
                     layout=w.Layout(width="90%"))
    buttons = [w.Button(description=f"{k} · {label}", layout=w.Layout(width="150px")) for k, label in RATINGS.items()]
    back, skip = w.Button(description="◀ Zurück"), w.Button(description="Überspringen ▶")

    def show():
        row = session.current()
        player.clear_output()
        if row is None:
            header.value = f"<b>Fertig: alle {len(session.plan)} Proben bewertet.</b> Weiter mit der Auswertung unten."
            return
        lines = _describe(session, row, model_from, blind)
        header.value = f"<b>{lines[0]}</b>" + "".join(f"<br>{line}" for line in lines[1:])
        rated = session.rated().get(row["id"])
        comment.value = rated[1] if rated else ""
        path = audio_path(folder, row["id"])
        with player:
            if path is None:
                print(f"Audiodatei fehlt für {row['id']}: erst die Proben erzeugen.")
            else:
                display(Audio(filename=str(path), autoplay=autoplay))

    def guarded(action):
        def handler(_):
            try:
                action()
                show()
            except Exception:
                with log:
                    traceback.print_exc()
        return handler

    for k, button in zip(RATINGS, buttons):
        button.on_click(guarded(lambda k=k: session.rate(k, comment.value)))
    back.on_click(guarded(session.back))
    skip.on_click(guarded(session.skip))
    display(w.VBox([header, player, w.HBox(buttons), comment, w.HBox([back, skip]), log]))
    show()
    return session


# ---- results -----------------------------------------------------------------------------------
def rank_corr(a, b) -> float:
    """Spearman rank correlation of two equally long sequences, ignoring pairs with a NaN."""
    a, b = pd.Series(np.asarray(a, dtype=float)), pd.Series(np.asarray(b, dtype=float))
    ok = a.notna() & b.notna()
    if ok.sum() < 5 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return float("nan")
    return float(np.corrcoef(a[ok].rank(), b[ok].rank())[0, 1])


def _within_corr(x: pd.Series, y: pd.Series, groups: pd.Series) -> float:
    """Rank correlation after taking out the group means: only differences within a group count."""
    ok = (x.notna() & y.notna()).to_numpy()
    if ok.sum() < 5:
        return float("nan")
    g = groups.to_numpy()[ok]
    rx, ry = (pd.Series(v.to_numpy(dtype=float)[ok]).rank() for v in (x, y))
    rx, ry = rx - rx.groupby(g).transform("mean"), ry - ry.groupby(g).transform("mean")
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _interval(values, level: float = 0.9, n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    """Bootstrap interval of the mean."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        mean = float(values.mean()) if len(values) else float("nan")
        return mean, mean
    means = np.random.default_rng(seed).choice(values, (n_boot, len(values))).mean(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, (1 + level) / 2))


def rated(plan: pd.DataFrame, ratings: pd.DataFrame, features: pd.DataFrame | None = None) -> pd.DataFrame:
    """The rated samples of the plan with rating (float), comment and, if given, note statistics."""
    df = plan.merge(ratings[[c for c in ("id", "bewertung", "kommentar") if c in ratings]], on="id")
    if features is not None and len(features):
        df = df.merge(features, on="id", how="left")
    df["bewertung"] = df["bewertung"].astype(float)
    return df


def summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Ratings per group: mean with its 90 % bootstrap interval (von, bis), shares 4-5 and 1-2."""
    rows = {}
    for name, s in df.groupby(by, sort=False)["bewertung"]:
        low, high = _interval(s.to_numpy())
        rows[name] = {"Proben": len(s), "Mittel": s.mean(), "von": low, "bis": high,
                      "Anteil 4-5": (s >= 4).mean(), "Anteil 1-2": (s <= 2).mean()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = by
    return table.sort_values("Mittel", ascending=False)


def results(plan: pd.DataFrame, ratings: pd.DataFrame, features: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Ratings per model, setting, both and composer, the favourites, and how the ratings go with
    the note statistics (rank correlation; > 0: more of it, better ratings)."""
    df = rated(plan, ratings, features)
    out = {"modelle": summary(df, "model"), "einstellungen": summary(df, "setting"),
           "modell_x_einstellung": df.pivot_table(index="model", columns="setting", values="bewertung", aggfunc="mean"),
           "komponisten": summary(df.assign(composer=df["composer"].replace("", "ohne Vorgabe")), "composer"),
           "favoriten": df.sort_values("bewertung", ascending=False, kind="stable")
                          .head(10)[["id", "model", "setting", "composer", "bewertung", "kommentar"]]}
    if features is not None and len(features):
        corr = {label: rank_corr(df[key], df["bewertung"]) for key, label in SAMPLE_FEATURES.items() if key in df}
        out["zusammenhang"] = (pd.Series(corr, name="Rangkorrelation mit deiner Bewertung").dropna()
                               .sort_values(key=np.abs, ascending=False).to_frame())
    return out


# ---- a closer look at the ratings, without listening ---------------------------------------------
def feature_profile(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per feature: rank correlation with the rating over all samples (``Zusammenhang``) and only
    within the same model and setting (``bereinigt``: e.g. that one setting plays more monotonously
    and is rated lower no longer counts), medians of the samples rated 4-5, 3 and 1-2 and of
    ``reference`` (real music)."""
    y = df["bewertung"].astype(float)
    cells = df["model"].astype(str) + "|" + df["setting"].astype(str)
    bands = {"gut (4-5)": y >= 4, "mittel (3)": y == 3, "schlecht (1-2)": y <= 2}
    rows = []
    for key, label in FEATURES.items():
        if key not in df:
            continue
        x = df[key].astype(float)
        row = {"Merkmal": label, "Zusammenhang": rank_corr(x, y), "bereinigt": _within_corr(x, y, cells)}
        row.update({name: x[mask].median() for name, mask in bands.items()})
        if reference is not None:
            row["echt"] = reference[key].median()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Merkmal").sort_values("bereinigt", key=np.abs, ascending=False)


def _percentiles(table: pd.DataFrame, columns: list[str], sorted_values, missing: float = 0.5) -> np.ndarray:
    """Mid-rank position (0..1) of every value within ``sorted_values``, one column per feature."""
    out = np.full((len(table), len(columns)), missing, dtype=float)
    for j, (column, s) in enumerate(zip(columns, sorted_values)):
        s = np.asarray(s, dtype=float)
        v = table[column].to_numpy(dtype=float) if column in table else np.full(len(table), np.nan)
        ok = ~np.isnan(v)
        if len(s) and ok.any():
            out[ok, j] = (np.searchsorted(s, v[ok], "left") + np.searchsorted(s, v[ok], "right")) / (2 * len(s))
    return out


def realism(table: pd.DataFrame, reference: pd.DataFrame, columns=None) -> np.ndarray:
    """How typical the note statistics of each sample are for real music (``reference``): one minus
    the mean distance of its feature percentiles from the middle. 1 = median in every feature."""
    columns = list(columns or FEATURES)
    u = _percentiles(table, columns, [np.sort(reference[c].dropna().to_numpy(dtype=float)) for c in columns],
                     missing=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # samples without notes stay NaN
        return 1.0 - np.nanmean(np.abs(2.0 * u - 1.0), axis=1)


@dataclass
class TasteScore:
    """Predicts your rating from the note statistics of a sample.

    Ridge regression on per-feature percentiles within the rated samples, which makes it robust to
    outliers and units. ``alpha`` is chosen by leave-one-out; ``loo_corr`` is the rank correlation of
    the held-out scores with the ratings, i.e. how well it ranks samples it has not seen.
    """

    columns: list[str]
    sorted_values: list[list[float]]
    center: list[float]
    scale: list[float]
    weights: list[float]
    intercept: float
    alpha: float
    loo_corr: float

    @classmethod
    def fit(cls, df: pd.DataFrame, columns=None,
            alphas=(1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)) -> tuple["TasteScore", np.ndarray]:
        """Fit on rated samples (``bewertung`` and feature columns). Returns the score and, for every
        row of ``df`` with a rating, its held-out score: the features' part of the prediction of a
        fit without that row, plus the mean rating.

        The held-out intercept is left out on purpose. Without that row it is the mean of the other
        ratings, so it is lower the better the row was rated; with weak features that alone would
        rank the samples upside down (rank correlation near -1 instead of 0)."""
        columns = list(columns or FEATURES)
        df = df[df["bewertung"].notna()]
        y = df["bewertung"].to_numpy(dtype=float)
        sorted_values = [np.sort(df[c].dropna().to_numpy(dtype=float)) for c in columns]
        u = _percentiles(df, columns, sorted_values)
        center, scale = u.mean(axis=0), u.std(axis=0)
        scale[scale < 1e-12] = 1.0
        x = (u - center) / scale
        n, p = x.shape
        yc = y - y.mean()
        best = None
        for alpha in alphas:
            solve = np.linalg.solve(x.T @ x + alpha * np.eye(p), x.T)
            hat = x @ solve
            leverage = np.diag(hat) + 1.0 / n  # the intercept is a free parameter too
            loo = y - (yc - hat @ yc) / (1.0 - leverage)
            error = float(np.mean((y - loo) ** 2))
            if best is None or error < best[0]:
                best = (error, alpha, loo, solve @ yc)
        _, alpha, loo, weights = best
        held_out = y.mean() + loo - (y.sum() - y) / (n - 1)  # minus the intercept of the fit without the row
        score = cls(columns, [s.tolist() for s in sorted_values], center.tolist(), scale.tolist(), weights.tolist(),
                    float(y.mean()), float(alpha), rank_corr(held_out, y))
        return score, held_out

    def score(self, table: pd.DataFrame) -> np.ndarray:
        """Predicted rating of every row of a feature table."""
        u = _percentiles(table, self.columns, self.sorted_values)
        return self.intercept + ((u - np.asarray(self.center)) / np.asarray(self.scale)) @ np.asarray(self.weights)

    def weights_table(self) -> pd.DataFrame:
        """Change of the predicted rating per standard deviation of a feature (rank), largest first."""
        index = pd.Index([FEATURES.get(c, c) for c in self.columns], name="Merkmal")
        return pd.DataFrame({"Gewicht": self.weights}, index=index).sort_values("Gewicht", key=np.abs, ascending=False)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "TasteScore":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def load_or_fit_taste(folder, df: pd.DataFrame) -> tuple[TasteScore, bool]:
    """The taste score saved in ``folder``, fitted on ``df`` and saved the first time. Returns (score, new)."""
    path = Path(folder) / TASTE
    if path.exists():
        return TasteScore.load(path), False
    taste, _ = TasteScore.fit(df)
    taste.save(path)
    return taste, True


def best_of_estimate(df: pd.DataFrame, scores: dict, k: int = 4, max_groups: int = 2000, seed: int = 0) -> pd.DataFrame:
    """What keeping only the best-scored of ``k`` samples would have given, from ratings already
    there: all groups of ``k`` samples of the same model and setting (at most ``max_groups`` per
    pair), the best one of each by every score, against all of them."""
    y = df["bewertung"].to_numpy(dtype=float)
    cells = (df["model"].astype(str) + "|" + df["setting"].astype(str)).to_numpy()
    rng = np.random.default_rng(seed)
    groups = []
    for cell in pd.unique(cells):
        idx = np.flatnonzero(cells == cell)
        if len(idx) < k:
            continue
        if math.comb(len(idx), k) <= max_groups:
            groups += [np.array(g) for g in itertools.combinations(idx, k)]
        else:
            groups += [rng.choice(idx, k, replace=False) for _ in range(max_groups)]
    if not groups:
        return pd.DataFrame()

    def row(name, picked):
        return {"Auswahl": name, "Mittel": picked.mean(), "Anteil 4-5": (picked >= 4).mean(),
                "Anteil 1-2": (picked <= 2).mean()}

    rows = [row("zufällig (wie bisher)", y[np.concatenate(groups)])]
    for name, s in scores.items():
        s = np.nan_to_num(np.asarray(s, dtype=float), nan=-np.inf)
        rows.append(row(f"beste von {k} nach {name}", np.array([y[g[np.argmax(s[g])]] for g in groups])))
    return pd.DataFrame(rows).set_index("Auswahl")


def retest(plan: pd.DataFrame, ratings: pd.DataFrame, earlier_ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Samples heard in both rounds: both ratings per sample and how well they agree."""
    rep = plan.loc[plan["setting"] == REPEAT, ["id", "quelle", "model"]]
    first = earlier_ratings.set_index("id")["bewertung"].astype(float)
    second = ratings.set_index("id")["bewertung"].astype(float)
    table = rep.assign(runde1=rep["quelle"].map(first), runde2=rep["id"].map(second))
    table = table.dropna(subset=["runde1", "runde2"]).reset_index(drop=True)
    diff = table["runde2"] - table["runde1"]
    agreement = pd.Series({"Proben": len(table), "Rangkorrelation": rank_corr(table["runde1"], table["runde2"]),
                           "gleich bewertet": (diff == 0).mean(), "höchstens 1 daneben": (diff.abs() <= 1).mean(),
                           "Runde 2 minus Runde 1": diff.mean()}, name="Wiederholung")
    return table, agreement


# ---- hear samples again, not blind ---------------------------------------------------------------
def favourites(plan: pd.DataFrame, ratings: pd.DataFrame, features: pd.DataFrame | None = None,
               prompts: dict | None = None, keep=(5, 4)) -> pd.DataFrame:
    """The samples with one of the ratings in ``keep``, best first, with the title of a continued opening."""
    df = rated(plan, ratings, features)
    df = df[df["bewertung"].isin([float(k) for k in keep])]
    df = df.sort_values(["bewertung", "id"], ascending=[False, True]).reset_index(drop=True)
    titles = {pid: p.get("title", "") for pid, p in (prompts or {}).items()}
    return df.assign(titel=df["prompt"].map(titles).fillna(""))


STATS_SHOWN = (("density", "{:.1f} Noten/s"), ("duration_median", "Notendauer {:.2f} s"),
               ("pitch_range", "Tonumfang {:.0f}"), ("pitch_class_entropy", "Entropie {:.2f} Bit"),
               ("pause_max", "längste Pause {:.1f} s"))


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def _sample_html(row: dict) -> str:
    rating = int(row["bewertung"])
    parts = [f"<b>{html.escape(str(row['id']))} · {rating} ({html.escape(RATINGS[rating])})</b>",
             html.escape(str(row["model"])), html.escape(str(row["setting"]))]
    if _text(row.get("composer")):
        parts.append(html.escape(row["composer"]))
    if _text(row.get("prompt")):
        title = _text(row.get("titel")) or row["prompt"]
        parts.append(f"Prompt: {html.escape(title)} (Modell ab {float(row.get('model_from') or 0):.1f} s)")
    lines = [" · ".join(parts)]
    stats = [fmt.format(row[key]) for key, fmt in STATS_SHOWN if key in row and pd.notna(row[key])]
    if stats:
        lines.append("<small>" + " · ".join(stats) + "</small>")
    if _text(row.get("kommentar")):
        lines.append(f"<i>{html.escape(row['kommentar'])}</i>")
    return "<br>".join(lines)


def continuation_audio(folder, sample_id: str, start_s: float) -> Path | None:
    """The sample from ``start_s`` on, i.e. the model's part of a continuation (cut once, then reused)."""
    from ..audio import cut_audio

    src = audio_path(folder, sample_id)
    if src is None:
        return None
    out = src.with_name(f"{sample_id}_modell{src.suffix}")
    if out.exists():
        return out
    try:
        return cut_audio(src, start_s, out)
    except (OSError, ValueError, subprocess.CalledProcessError):  # a broken file should not stop the page
        return None


def show_samples(folder, table: pd.DataFrame, page: int = 1, per_page: int = 10, continuation: bool = True) -> None:
    """Players for one page of ``table`` (e.g. from :func:`favourites`) with model, setting and
    comment. Continuations get a second player with the model's part alone."""
    from IPython.display import HTML, Audio, display

    pages = max(1, -(-len(table) // per_page))
    page = min(max(int(page), 1), pages)
    display(HTML(f"<b>Seite {page} von {pages}</b> · {len(table)} Proben"))
    for row in table.iloc[(page - 1) * per_page: page * per_page].to_dict("records"):
        display(HTML(_sample_html(row)))
        path = audio_path(folder, row["id"])
        if path is None:
            print(f"Audiodatei fehlt für {row['id']}")
            continue
        display(Audio(filename=str(path)))
        start = float(row.get("model_from") or 0)
        if continuation and _text(row.get("prompt")) and start > 0:
            cut = continuation_audio(folder, row["id"], start)
            if cut is not None:
                display(HTML(f"<small>nur das Modell, ab {start:.1f} s:</small>"))
                display(Audio(filename=str(cut)))


def export_samples(folder, table: pd.DataFrame, dest) -> Path:
    """Copy audio and MIDI of the samples in ``table`` to ``dest`` with telling names
    (rating_id_model_setting_composer) and write the table there as ``liste.csv``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = []
    for row in table.to_dict("records"):
        parts = [str(int(row["bewertung"])), row["id"], row["model"], row["setting"], _text(row.get("composer"))]
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", "_".join(p for p in parts if p))
        for src in (audio_path(folder, row["id"]), Path(folder) / SAMPLES / f"{row['id']}.mid"):
            if src is not None and src.exists():
                shutil.copyfile(src, dest / f"{stem}{src.suffix}")
        names.append(stem)
    table.assign(datei=names).to_csv(dest / "liste.csv", index=False)
    return dest


# ---- sampling statistics without listening -------------------------------------------------------
SHOWN = ["duration_median", "polyphony", "velocity_std", "pitch_range", "pitch_class_entropy", "pause_max"]


def sampling_statistics(gens: dict, reference: pd.DataFrame, variants: dict[str, dict], n: int = 64,
                        length: int = 1000, seed: int = 0, pause_s: float = 3.0) -> pd.DataFrame:
    """Note statistics of excerpts without conditions per model and sampling variant, next to the
    real excerpts (``reference``, a feature table). ``Überlappung`` is the mean over all features."""
    def row(table, **head):
        values = {FEATURES[k]: table[k].mean() for k in SHOWN}
        return {**head, **values, f"Anteil Pause ≥ {pause_s:g} s": float((table["pause_max"] >= pause_s).mean())}

    rows = [row(reference, Modell="echt", Variante="", **{"Überlappung": 1.0})]
    for name, gen in gens.items():
        for variant, kw in variants.items():
            excerpts = model_excerpts(gen, n, length, None, temperature=kw.get("temperature", 1.0),
                                      top_p=kw.get("top_p", 0.95), seed=seed)
            table = feature_table(excerpts, gen.info)
            overlap = compare_features(reference, table)["Überlappung"].mean()
            rows.append(row(table, Modell=name, Variante=variant, **{"Überlappung": overlap}))
    return pd.DataFrame(rows)


def save_prompts(folder, prompts: dict, name: str = PROMPTS) -> None:
    """Openings (prompts, or with ``name=ANCHORS`` the real openings of a follow-up round) as JSON."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / name).write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")


def load_prompts(folder, name: str = PROMPTS) -> dict | None:
    path = Path(folder) / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

"""Blind listening test: samples from several models and settings, rated 1-5 by ear.

One folder per test (e.g. on Google Drive) holds everything, so a test can be paused and resumed:

- ``plan.csv``: one row per sample. ``id`` (p001 … in listening order), ``model``, ``setting``,
  ``composer`` (for information), ``condition`` (composer handed to the model, empty = none),
  ``prompt`` (id of a real opening the model continues, empty = free) and ``seed``.
- ``prompts.json``: the openings (tokens, composer, title) used by settings with a prompt.
- ``proben/<id>.mid`` and ``proben/<id>.mp3``: the samples, silence before the first note removed.
- ``merkmale.csv``: note statistics of the generated part of every sample.
- ``bewertungen.csv``: ``id, bewertung, kommentar, zeit``; the last entry per id counts.
"""

from __future__ import annotations

import json
import re
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ..tokenization.cache import load_split
from ..training.data import PITCH, TIMESHIFT, TokenInfo
from .metrics import FEATURES, compare_features, excerpt_features, feature_table, lead_in
from .sets import model_excerpts

RATINGS = {1: "gefällt mir nicht", 2: "eher nicht", 3: "geht so", 4: "gefällt mir", 5: "sehr schön"}
PLAN, PROMPTS, FEATURES_FILE, RATINGS_FILE, SAMPLES = "plan.csv", "prompts.json", "merkmale.csv", "bewertungen.csv", "proben"
SAMPLE_FEATURES = {**FEATURES, "lead_in": "Stille am Anfang (s)", "seconds": "Länge (s)"}


# ---- prompts ---------------------------------------------------------------------------------
def opening(ids, info: TokenInfo, seconds: float) -> list[int]:
    """Tokens of the first ``seconds`` of a piece: everything before the TimeShift that passes them."""
    ids = np.asarray(ids, dtype=np.int64)
    ticks = np.cumsum(info.timeshift_ticks[ids])
    over = np.flatnonzero((info.kind[ids] == TIMESHIFT) & (ticks * info.sec_per_tick > seconds))
    return ids[: int(over[0]) if len(over) else len(ids)].tolist()


def pick_prompts(cache_dir, info: TokenInfo, composers: dict[str, str], per_composer: int, seconds: float,
                 seed: int = 0, min_notes: int = 12) -> dict[str, dict]:
    """Openings of different test pieces, ``per_composer`` for every composer.

    ``composers`` maps a short name (as in the plan) to the full name in the cache's
    ``canonical_composer`` column. Openings with fewer than ``min_notes`` notes are skipped.
    Returns {prompt id: {"composer", "title", "tokens"}}.
    """
    tokens, offsets, pieces = load_split(cache_dir, "test")
    rng = np.random.default_rng(seed)
    prompts = {}
    for short, label in composers.items():
        found = 0
        for p in rng.permutation(np.flatnonzero((pieces["canonical_composer"] == label).to_numpy())):
            ids = opening(tokens[int(offsets[p]):int(offsets[p + 1])], info, seconds)
            if (info.kind[np.asarray(ids, dtype=np.int64)] == PITCH).sum() < min_notes:
                continue
            found += 1
            prompts[f"{short.lower()}_{found}"] = {"composer": short, "title": str(pieces.loc[p, "canonical_title"]),
                                                  "tokens": [int(t) for t in ids]}
            if found == per_composer:
                break
        if found < per_composer:
            raise ValueError(f"only {found} usable test pieces for {label!r}")
    return prompts


# ---- plan --------------------------------------------------------------------------------------
def make_plan(models: dict[str, bool], settings: dict[str, dict], composers: list[str], per_setting: int,
              prompts: dict[str, dict] | None = None, seed: int = 0, blind: bool = True) -> pd.DataFrame:
    """One row per sample.

    ``models`` maps a run name to whether it knows composers (False: no condition, e.g. the
    baseline). Within every model and setting the composers take turns. Settings with
    ``"prompt": True`` continue the composer's openings in turn, the same ones for every model.
    With ``blind`` the rows are shuffled; the ids p001 … follow the listening order.
    """
    by_composer: dict[str, list[str]] = {}
    for pid, p in (prompts or {}).items():
        by_composer.setdefault(p["composer"], []).append(pid)
    rows = []
    for model, conditional in models.items():
        for s, (setting, cfg) in enumerate(settings.items()):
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
                             "condition": composer if conditional else "", "prompt": prompt, "seed": 1000 * s + i})
    plan = pd.DataFrame(rows)
    if blind:
        plan = plan.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    plan.insert(0, "id", [f"p{i + 1:03d}" for i in range(len(plan))])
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


# ---- samples -----------------------------------------------------------------------------------
def trim_lead(tokens: list[int], info: TokenInfo) -> tuple[list[int], float]:
    """Drop the time shifts before the first note; returns the tokens and the dropped seconds."""
    i, ticks = 0, 0
    while i < len(tokens) and info.kind[tokens[i]] == TIMESHIFT:
        ticks += int(info.ticks[tokens[i]])
        i += 1
    return list(tokens[i:]), ticks * info.sec_per_tick


def make_sample(gen, row, settings: dict, prompts: dict, seconds: float, max_silence: float | None):
    """Generate one sample of the plan. Returns (all tokens, number of prompt tokens)."""
    cfg = settings[row["setting"]]
    condition = {"composer": row["condition"]} if row["condition"] else None
    prompt = prompts[row["prompt"]]["tokens"] if row["prompt"] else None
    tokens, _ = gen.piece(condition, seconds=seconds, temperature=cfg["temperature"], top_p=cfg["top_p"],
                          cfg_scale=cfg["cfg"] if condition else 1.0, seed=int(row["seed"]), prompt=prompt,
                          max_silence=max_silence)
    return tokens, len(prompt or [])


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


def generate_all(gens: dict, plan: pd.DataFrame, settings: dict, prompts: dict, folder, seconds: float,
                 max_silence: float | None, soundfont, log=print) -> pd.DataFrame:
    """Generate, save and render every sample of the plan that is still missing. Returns the features."""
    from ..audio import render_audio

    folder = Path(folder)
    (folder / SAMPLES).mkdir(parents=True, exist_ok=True)
    path = folder / FEATURES_FILE
    done = pd.read_csv(path, dtype={"id": str}) if path.exists() else pd.DataFrame(columns=["id"])
    rows = done.to_dict("records")
    have = set(done["id"])
    todo = plan[~plan["id"].isin(have) & plan["model"].isin(list(gens))]
    skipped = sorted(set(plan["model"]) - set(gens))
    if skipped:
        log(f"Übersprungen (Modell nicht geladen): {', '.join(skipped)}")
    started = time.time()
    for n, row in enumerate(todo.to_dict("records"), start=1):
        gen = gens[row["model"]]
        tokens, n_prompt = make_sample(gen, row, settings, prompts, seconds, max_silence)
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
def _ranked_corr(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    if ok.sum() < 5 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return float("nan")
    return float(np.corrcoef(a[ok].rank(), b[ok].rank())[0, 1])


def results(plan: pd.DataFrame, ratings: pd.DataFrame, features: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Ratings per model, per setting and both, the favourites, and how the ratings go with the
    note statistics (rank correlation; > 0: more of it, better ratings)."""
    df = plan.merge(ratings[["id", "bewertung", "kommentar"]], on="id")
    if features is not None and len(features):
        df = df.merge(features, on="id", how="left")
    df["bewertung"] = df["bewertung"].astype(float)

    def summary(by):
        g = df.groupby(by, sort=False)["bewertung"]
        return pd.DataFrame({"Proben": g.size(), "Mittel": g.mean(), "Anteil 4-5": g.apply(lambda s: (s >= 4).mean()),
                             "Anteil 1-2": g.apply(lambda s: (s <= 2).mean())}).sort_values("Mittel", ascending=False)

    out = {"modelle": summary("model"), "einstellungen": summary("setting"),
           "modell_x_einstellung": df.pivot_table(index="model", columns="setting", values="bewertung", aggfunc="mean"),
           "favoriten": df.sort_values("bewertung", ascending=False, kind="stable")
                          .head(10)[["id", "model", "setting", "composer", "bewertung", "kommentar"]]}
    if features is not None and len(features):
        corr = {label: _ranked_corr(df[key], df["bewertung"]) for key, label in SAMPLE_FEATURES.items() if key in df}
        out["zusammenhang"] = (pd.Series(corr, name="Rangkorrelation mit deiner Bewertung").dropna()
                               .sort_values(key=np.abs, ascending=False).to_frame())
    return out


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


def save_prompts(folder, prompts: dict) -> None:
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / PROMPTS).write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")


def load_prompts(folder) -> dict | None:
    path = Path(folder) / PROMPTS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

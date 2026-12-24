"""Silence limit, listening test plan, samples, ratings and results."""

import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import make_score
from musgen.audio import normalize_wav, read_wav, write_wav
from musgen.evaluation import listening as hoer
from musgen.evaluation.metrics import feature_table, silences
from musgen.inference import Generator
from musgen.model.generate import SilenceLimit, TSDGrammar, generate
from musgen.model.gpt import GPT, GPTConfig
from musgen.tokenization.tokenizer import build_tokenizer, encode, load_config
from musgen.training.data import PITCH, TIMESHIFT, TokenInfo, build_spec
from musgen.training.train import pad_vocab


@pytest.fixture
def tok(tsd_config_path):
    return build_tokenizer(load_config(tsd_config_path))


@pytest.fixture
def gen(synthetic_cache, tok):
    info = TokenInfo(tok.vocab)
    spec = build_spec(synthetic_cache, info, 64, n_samples=200)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=pad_vocab(info.size + spec.n_tokens), context=64, n_layer=1, n_head=2,
                          d_model=32, ffn_hidden=64, dropout=0.0))
    return Generator(model.eval(), spec, info, tok, TSDGrammar(info, model.cfg.vocab_size), step=0)


class LongPauses(torch.nn.Module):
    """Stand-in model that strongly prefers the longest TimeShift whenever one is allowed."""

    def __init__(self, info, vocab_size):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.cfg = types.SimpleNamespace(context=4096, vocab_size=vocab_size)
        self.bias = torch.zeros(vocab_size)
        longest = int(np.argmax(np.where(info.kind == TIMESHIFT, info.ticks, -1)))
        self.bias[longest] = 8.0

    def forward(self, idx, cache=None, use_cache=False):
        return self.bias.expand(idx.shape[0], idx.shape[1], -1).clone(), (0 if use_cache else None)


def notes_of(tokens, info):
    from musgen.evaluation.metrics import note_arrays

    onset, _, _, duration = note_arrays(np.asarray(tokens), info)
    return onset, duration


def test_silence_limit_keeps_pauses_short(tok):
    info = TokenInfo(tok.vocab)
    model = LongPauses(info, 448)
    grammar = TSDGrammar(info, 448)
    free = generate(model, [400], 300, primer=[info.bos_id], grammar=grammar, seed=0)
    onset, duration = notes_of(free, info)
    assert silences(onset, duration).max() * info.sec_per_tick > 3.0  # without a limit: long pauses
    limited = generate(model, [400], 300, primer=[info.bos_id], grammar=grammar, seed=0,
                       silence=SilenceLimit(info, 1.0, 448))
    onset, duration = notes_of(limited, info)
    assert len(onset) > 20
    assert silences(onset, duration).max() * info.sec_per_tick <= 1.0 + 1e-9
    assert onset[0] * info.sec_per_tick <= 1.0 + 1e-9  # also before the first note


def test_opening_and_prompts(synthetic_cache, tok):
    info = TokenInfo(tok.vocab)
    ids = encode(tok, make_score([(int(t * 960), 480, 60, 64) for t in np.arange(0, 6, 0.5)]))
    head = hoer.opening(ids, info, 2.2)
    onsets = notes_of(head, info)[0] * info.sec_per_tick
    assert onsets.max() <= 2.2 and len(onsets) == 5  # notes at 0, 0.5, ..., 2.0 s
    prompts = hoer.pick_prompts(synthetic_cache, info, {"Chopin": "Frédéric Chopin"}, per_composer=1, seconds=3.0)
    (pid, prompt), = prompts.items()
    assert pid == "chopin_1" and prompt["composer"] == "Chopin" and len(prompt["tokens"]) > 10
    with pytest.raises(ValueError):
        hoer.pick_prompts(synthetic_cache, info, {"Chopin": "Frédéric Chopin"}, per_composer=5, seconds=3.0)


def test_plan_is_balanced_blind_and_stable(tmp_path):
    settings = {"A": {"prompt": False}, "C": {"prompt": True}}
    prompts = {f"{c.lower()}_{i}": {"composer": c, "tokens": [1]} for c in ("Bach", "Chopin") for i in (1, 2)}
    plan = hoer.make_plan({"base": False, "m1": True}, settings, ["Bach", "Chopin"], 4, prompts, seed=3)
    assert len(plan) == 16 and list(plan["id"]) == [f"p{i:03d}" for i in range(1, 17)]
    assert (plan.groupby(["model", "setting"]).size() == 4).all()
    free_base = plan[(plan["model"] == "base") & (plan["setting"] == "A")]
    assert (free_base["condition"] == "").all() and (free_base["composer"] == "").all()
    m1 = plan[plan["model"] == "m1"]
    assert sorted(m1[m1["setting"] == "A"]["condition"]) == ["Bach", "Bach", "Chopin", "Chopin"]
    prompted = plan[plan["setting"] == "C"].sort_values(["model", "seed"])
    assert list(prompted[prompted["model"] == "base"]["prompt"]) == list(prompted[prompted["model"] == "m1"]["prompt"])
    assert set(prompted["prompt"]) == set(prompts)
    again = hoer.make_plan({"base": False, "m1": True}, settings, ["Bach", "Chopin"], 4, prompts, seed=3)
    assert again.equals(plan)
    ordered = hoer.make_plan({"base": False, "m1": True}, settings, ["Bach", "Chopin"], 4, prompts, blind=False)
    assert list(ordered["model"]) == ["base"] * 8 + ["m1"] * 8
    saved, new = hoer.load_or_make_plan(tmp_path, lambda: plan)
    loaded, again_new = hoer.load_or_make_plan(tmp_path, lambda: None)
    assert new and not again_new and loaded.equals(plan)


def test_rating_session(tmp_path):
    plan = pd.DataFrame({"id": ["p001", "p002", "p003"], "prompt": ["", "", ""]})
    session = hoer.RatingSession(tmp_path, plan)
    assert session.current()["id"] == "p001" and session.progress() == (0, 3)
    session.rate(4, " schön ")
    assert session.current()["id"] == "p002"
    session.skip()
    session.rate(2)
    assert session.current()["id"] == "p002"  # the next unrated one, wrapping around
    session.back()
    assert session.current()["id"] == "p001"
    session.rate(5, "doch sehr schön")  # a new rating replaces the old one
    session.rate(3)
    assert session.current() is None and session.progress() == (3, 3)
    ratings = hoer.load_ratings(tmp_path).set_index("id")
    assert ratings.loc["p001", "bewertung"] == 5 and ratings.loc["p001", "kommentar"] == "doch sehr schön"
    with pytest.raises(ValueError):
        hoer.save_rating(tmp_path, "p001", 6)
    assert hoer.RatingSession(tmp_path, plan).current() is None  # resumes where it stopped


def test_generate_all_ratings_and_results(gen, synthetic_cache, tmp_path, monkeypatch):
    rendered = []

    def fake_render(midi, out, soundfont, **_):
        rendered.append(out)
        out.write_bytes(b"mp3")
        return out

    monkeypatch.setattr("musgen.audio.render_audio", fake_render)
    settings = {"A": {"temperature": 1.0, "top_p": 0.95, "cfg": 1.5, "prompt": False},
                "C": {"temperature": 1.0, "top_p": 0.95, "cfg": 1.5, "prompt": True}}
    prompts = hoer.pick_prompts(synthetic_cache, gen.info, {"Chopin": "Frédéric Chopin"}, 1, seconds=1.0,
                               min_notes=3)
    plan = hoer.make_plan({"a": False, "b": True}, settings, ["Chopin"], 2, prompts)
    features = hoer.generate_all({"a": gen, "b": gen}, plan, settings, prompts, tmp_path, seconds=1.5,
                                 max_silence=1.0, soundfont=None, log=lambda *_: None)
    assert sorted(features["id"]) == sorted(plan["id"]) and len(rendered) == len(plan)
    assert all((tmp_path / "proben" / f"{i}.mid").exists() for i in plan["id"])
    prompted = features.set_index("id").loc[plan.loc[plan["prompt"] != "", "id"]]
    assert prompted["lead_in"].isna().all() and (prompted["model_from"] >= 0).all()
    assert (features["pause_max"].dropna() <= 1.0 + 1e-9).all()  # NaN: fewer than two notes
    again = hoer.generate_all({"a": gen, "b": gen}, plan, settings, prompts, tmp_path, seconds=1.5,
                              max_silence=1.0, soundfont=None, log=lambda *_: None)
    assert len(rendered) == len(plan) and len(again) == len(plan)  # nothing generated twice

    for i, sample_id in enumerate(plan["id"]):
        hoer.save_rating(tmp_path, sample_id, 1 + i % 5)
    res = hoer.results(plan, hoer.load_ratings(tmp_path), features)
    assert set(res["modelle"].index) == {"a", "b"} and res["modelle"]["Proben"].sum() == len(plan)
    assert set(res["einstellungen"].index) == {"A", "C"}
    assert res["modell_x_einstellung"].shape == (2, 2) and len(res["favoriten"]) == len(plan)
    assert "zusammenhang" in res
    modelle = res["modelle"]
    assert ((modelle["von"] <= modelle["Mittel"]) & (modelle["Mittel"] <= modelle["bis"])).all()
    assert set(res["komponisten"].index) == {"ohne Vorgabe", "Chopin"}  # model a plays A without a composer


def synthetic_ratings(n=120, seed=0):
    """Rated samples of 5 models x 3 settings (8 each) whose rating goes with two features."""
    from musgen.evaluation.metrics import FEATURES

    rng = np.random.default_rng(seed)
    df = pd.DataFrame({key: rng.normal(size=n) for key in FEATURES})
    df.insert(0, "id", [f"p{i + 1:03d}" for i in range(n)])
    df["model"] = [f"m{i % 5}" for i in range(n)]
    df["setting"] = [f"s{(i // 5) % 3}" for i in range(n)]
    signal = df["pitch_class_entropy"] - 0.5 * df["density"]
    df["bewertung"] = np.clip(np.round(3 + 1.2 * signal + rng.normal(scale=0.5, size=n)), 1, 5)
    return df


def test_taste_score_and_best_of(tmp_path):
    df = synthetic_ratings()
    taste, loo = hoer.TasteScore.fit(df)
    assert taste.loo_corr > 0.6 and len(loo) == len(df)
    weights = taste.weights_table()["Gewicht"]
    assert weights.index[0] == "Tonklassen-Entropie (Bit)" and weights.iloc[0] > 0
    assert weights["Noten pro Sekunde"] < 0
    scores = taste.score(df)
    assert hoer.rank_corr(scores, df["bewertung"]) > 0.6
    assert np.isfinite(taste.score(pd.DataFrame({"density": [np.nan]}))).all()  # missing features count as typical
    taste.save(tmp_path / "geschmack.json")
    assert np.allclose(hoer.TasteScore.load(tmp_path / "geschmack.json").score(df), scores)
    first, new = hoer.load_or_fit_taste(tmp_path / "runde2", df)
    again, again_new = hoer.load_or_fit_taste(tmp_path / "runde2", df.iloc[:10])
    assert new and not again_new and again == first  # fitted once, then kept
    noise = df.assign(bewertung=np.random.default_rng(1).integers(1, 6, len(df)).astype(float))
    noisy, noisy_held = hoer.TasteScore.fit(noise)
    assert abs(noisy.loo_corr) < 0.3  # no signal: near 0, not near -1 (the held-out intercept is left out)
    picked = hoer.best_of_estimate(noise, {"Score": noisy_held})["Mittel"]
    assert abs(picked.iloc[1] - picked.iloc[0]) < 0.3  # and picking by it is no worse than chance

    est = hoer.best_of_estimate(df, {"perfekt": df["bewertung"], "Score": loo}, k=4)
    base = est.loc["zufällig (wie bisher)", "Mittel"]
    assert base == pytest.approx(df["bewertung"].mean())  # 8 samples per model and setting, each equally often
    assert est.loc["beste von 4 nach perfekt", "Mittel"] > est.loc["beste von 4 nach Score", "Mittel"] > base + 0.3
    assert est.loc["beste von 4 nach perfekt", "Anteil 1-2"] <= est.loc["zufällig (wie bisher)", "Anteil 1-2"]


def test_feature_profile_realism_and_retest():
    from musgen.evaluation.metrics import FEATURES

    df = synthetic_ratings()
    reference = pd.DataFrame({key: np.random.default_rng(2).normal(size=200) for key in FEATURES})
    profile = hoer.feature_profile(df, reference)
    entropy = profile.loc["Tonklassen-Entropie (Bit)"]
    assert profile.index[0] == "Tonklassen-Entropie (Bit)" and entropy["bereinigt"] > 0.3
    assert entropy["gut (4-5)"] > entropy["mittel (3)"] > entropy["schlecht (1-2)"] and abs(entropy["echt"]) < 0.3
    rng = np.random.default_rng(3)  # a feature that only goes with the setting, like the setting with the rating
    level = df["setting"].map({"s0": 0.0, "s1": 1.0, "s2": 2.0})
    confounded = df.assign(velocity_mean=level + 0.1 * rng.normal(size=len(df)),
                           bewertung=np.clip(np.round(2 + level + 0.7 * rng.normal(size=len(df))), 1, 5))
    velocity = hoer.feature_profile(confounded).loc["Velocity (Mittel)"]
    assert velocity["Zusammenhang"] > 0.5 and abs(velocity["bereinigt"]) < 0.25

    typical = pd.DataFrame({key: [reference[key].median()] for key in FEATURES})
    extreme = pd.DataFrame({key: [reference[key].max() + 1] for key in FEATURES})
    assert hoer.realism(typical, reference)[0] > 0.95 and hoer.realism(extreme, reference)[0] == pytest.approx(0.0)
    assert np.isnan(hoer.realism(pd.DataFrame({key: [np.nan] for key in FEATURES}), reference)[0])

    plan2 = pd.DataFrame({"id": [f"q00{i}" for i in range(1, 7)], "model": ["a"] * 6,
                          "setting": [hoer.REPEAT] * 5 + ["A"], "quelle": ["p001", "p002", "p003", "p004", "p005", ""]})
    first = pd.DataFrame({"id": ["p001", "p002", "p003", "p004", "p005"], "bewertung": [5, 4, 3, 2, 1]})
    second = pd.DataFrame({"id": list(plan2["id"]), "bewertung": [5, 3, 3, 1, 2, 4]})
    table, agree = hoer.retest(plan2, second, first)
    assert list(table["runde1"]) == [5, 4, 3, 2, 1] and list(table["runde2"]) == [5, 3, 3, 1, 2]
    assert agree["Proben"] == 5 and agree["gleich bewertet"] == pytest.approx(0.4)
    assert agree["höchstens 1 daneben"] == 1.0 and agree["Runde 2 minus Runde 1"] == pytest.approx(-0.2)
    assert agree["Rangkorrelation"] > 0.7


def test_follow_up_plan():
    plan1 = hoer.make_plan({"base": False, "m1": True}, {"A": {"prompt": False}, "B": {"prompt": False}},
                           ["Bach", "Chopin"], 6, seed=1)
    ratings1 = pd.DataFrame({"id": plan1["id"], "bewertung": [1 + i % 5 for i in range(len(plan1))]})
    repeats = hoer.pick_repeats(plan1, ratings1, 6, seed=0)
    got = ratings1.set_index("id")["bewertung"][repeats["id"]]
    assert len(repeats) == 6 and repeats["id"].is_unique
    assert ((got >= 4).sum(), (got == 3).sum(), (got <= 2).sum()) == (2, 2, 2)
    prompted = plan1.assign(prompt=["x" if i % 2 else "" for i in range(len(plan1))])
    assert (hoer.pick_repeats(prompted, ratings1, 6)["prompt"] == "").all()  # continuations would give themselves away
    assert len(hoer.pick_repeats(plan1, ratings1, 100)) == len(plan1)  # not more than there are

    settings = {"A": {"prompt": False}, "E": {"prompt": False, "nur_bedingt": True}}
    anchors = {"echt_bach_1": {"composer": "Bach", "title": "x", "tokens": [1]}}
    plan2 = hoer.make_plan({"base": False, "m1": True}, settings, ["Bach", "Chopin"], 2, seed=2, first_seed=100_000,
                           extra=hoer.extra_rows(anchors, repeats), prefix="q")
    assert len(plan2) == 2 + 2 + 2 + 1 + 6  # base A, m1 A, m1 E (no E without composers), real opening, repeats
    assert list(plan2["id"]) == [f"q{i:03d}" for i in range(1, 14)]
    generated = plan2[~plan2["setting"].isin([hoer.REAL, hoer.REPEAT])]
    assert (generated["seed"] >= 100_000).all() and set(generated["seed"]).isdisjoint(set(plan1["seed"]))
    assert not ((generated["model"] == "base") & (generated["setting"] == "E")).any()
    real = plan2[plan2["model"] == hoer.REAL]
    assert list(real["quelle"]) == ["echt_bach_1"] and list(real["composer"]) == ["Bach"]
    heard_again = plan2[plan2["setting"] == hoer.REPEAT].set_index("quelle").loc[repeats["id"]]
    assert list(heard_again["model"]) == list(repeats["model"]) and list(heard_again["seed"]) == list(repeats["seed"])


def test_follow_up_round_generates_copies_and_picks(gen, synthetic_cache, tmp_path, monkeypatch):
    rendered = []

    def fake_render(midi, out, soundfont, **_):
        rendered.append(out)
        out.write_bytes(b"mp3")
        return out

    monkeypatch.setattr("musgen.audio.render_audio", fake_render)
    quiet = dict(seconds=1.0, max_silence=1.0, soundfont=None, log=lambda *_: None)
    settings = {"A": {"temperature": 1.0, "top_p": 0.95, "cfg": 1.5, "prompt": False}}
    first, second = tmp_path / "runde1", tmp_path / "runde2"
    plan1 = hoer.make_plan({"a": False}, settings, ["Chopin"], 3)
    hoer.generate_all({"a": gen}, plan1, settings, {}, first, **quiet)
    ratings1 = pd.DataFrame({"id": plan1["id"], "bewertung": [5, 3, 1], "kommentar": ""})

    class Densest:
        """Stand-in taste score: more notes per second is better."""

        def __init__(self):
            self.calls = []

        def score(self, table):
            self.calls.append(len(table))
            return table["density"].to_numpy()

    taste = Densest()
    anchors = hoer.pick_anchors(synthetic_cache, gen.info, {"Bach": "Johann Sebastian Bach"}, 1, seconds=3.0,
                                exclude={"Piece 0"})
    assert list(anchors) == ["echt_bach_1"] and anchors["echt_bach_1"]["title"] == "Piece 1"
    with pytest.raises(ValueError):  # the only Chopin piece of the test split is excluded
        hoer.pick_anchors(synthetic_cache, gen.info, {"Chopin": "Frédéric Chopin"}, 1, 3.0, exclude={"Piece 0"})
    settings2 = {"F": {"temperature": 1.0, "top_p": 0.95, "cfg": 1.5, "prompt": False, "auswahl": 3}}
    plan2 = hoer.make_plan({"a": False}, settings2, ["Chopin"], 1, first_seed=100_000, prefix="q",
                           extra=hoer.extra_rows(anchors, hoer.pick_repeats(plan1, ratings1, 3)))
    with pytest.raises(ValueError):  # picking needs a score
        hoer.generate_all({"a": gen}, plan2, settings2, {}, tmp_path / "ohne", anchors=anchors, earlier=first, **quiet)
    features2 = hoer.generate_all({"a": gen}, plan2, settings2, {}, second, anchors=anchors, earlier=first,
                                  taste=taste, **quiet)
    assert sorted(features2["id"]) == sorted(plan2["id"]) and taste.calls == [3]
    assert len(rendered) == 3 + 2  # round 1, then the picked sample and the real opening; repeats are copied

    picked = plan2[plan2["setting"] == "F"].iloc[0]
    density = [hoer.sample_features(gen.piece(None, seconds=1.0, top_p=0.95, seed=int(picked["seed"]) + 100_000 * j,
                                              max_silence=1.0)[0], 0, gen.info)["density"] for j in range(3)]
    by_id = features2.set_index("id")
    assert by_id.loc[picked["id"], "density"] == pytest.approx(np.nanmax(density))

    before = pd.read_csv(first / hoer.FEATURES_FILE, dtype={"id": str}).set_index("id")
    for new, old in plan2.loc[plan2["setting"] == hoer.REPEAT, ["id", "quelle"]].itertuples(index=False):
        assert (second / "proben" / f"{new}.mid").read_bytes() == (first / "proben" / f"{old}.mid").read_bytes()
        assert by_id.loc[new, "density"] == pytest.approx(before.loc[old, "density"], nan_ok=True)
    real = plan2.loc[plan2["model"] == hoer.REAL, "id"].iloc[0]
    assert (second / "proben" / f"{real}.mid").exists() and 2.0 < by_id.loc[real, "seconds"] <= 3.0
    hoer.generate_all({"a": gen}, plan2, settings2, {}, second, anchors=anchors, earlier=first, taste=taste, **quiet)
    assert len(rendered) == 5 and taste.calls == [3]  # nothing twice


def test_favourites_show_and_export(tmp_path, monkeypatch):
    shown = []
    display_mod = types.SimpleNamespace(display=shown.append, HTML=lambda text: ("html", text),
                                        Audio=lambda filename, autoplay=False: ("audio", filename))
    monkeypatch.setitem(sys.modules, "IPython", types.SimpleNamespace(display=display_mod))
    monkeypatch.setitem(sys.modules, "IPython.display", display_mod)
    (tmp_path / "proben").mkdir()
    tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(2 * 44100) / 44100)
    for sid in ("p001", "p002", "p003"):
        write_wav(tmp_path / "proben" / f"{sid}.wav", tone, 44100)
        (tmp_path / "proben" / f"{sid}.mid").write_bytes(b"MThd")
    plan = pd.DataFrame({"id": ["p001", "p002", "p003"], "model": ["a", "b", "b"], "setting": ["A", "C", "A"],
                         "composer": ["", "Chopin", "Bach"], "condition": ["", "Chopin", "Bach"],
                         "prompt": ["", "chopin_1", ""], "seed": [0, 1, 2]})
    ratings = pd.DataFrame({"id": ["p001", "p002", "p003"], "bewertung": [4, 5, 2], "kommentar": ["", "wow <3", ""]})
    features = pd.DataFrame({"id": ["p001", "p002", "p003"], "model_from": [0.0, 1.5, 0.0], "density": [5.0, 6.0, 7.0]})
    prompts = {"chopin_1": {"composer": "Chopin", "title": "Etüde", "tokens": [1]}}
    fav = hoer.favourites(plan, ratings, features, prompts)
    assert list(fav["id"]) == ["p002", "p001"] and fav.loc[0, "titel"] == "Etüde"
    hoer.show_samples(tmp_path, fav)
    texts = [x[1] for x in shown if x[0] == "html"]
    assert "Seite 1 von 1" in texts[0] and "Prompt: Etüde (Modell ab 1.5 s)" in texts[1]
    assert "wow &lt;3" in texts[1] and "6.0 Noten/s" in texts[1]
    cut = tmp_path / "proben" / "p002_modell.wav"
    samples, _ = read_wav(cut)
    assert ("audio", str(cut)) in shown and len(samples) == 2 * 44100 - int(1.5 * 44100)
    assert abs(samples[0]).max() < 1e-3  # faded in, no click
    assert sum(x[0] == "audio" for x in shown) == 3  # p002 whole and the model's part, p001 whole
    shown.clear()
    hoer.show_samples(tmp_path, fav, page=5, per_page=1)  # past the end: the last page
    assert "Seite 2 von 2" in shown[0][1]
    dest = hoer.export_samples(tmp_path, fav, tmp_path / "favoriten")
    assert sorted(p.name for p in dest.iterdir()) == ["4_p001_a_A.mid", "4_p001_a_A.wav", "5_p002_b_C_Chopin.mid",
                                                     "5_p002_b_C_Chopin.wav", "liste.csv"]
    assert list(pd.read_csv(dest / "liste.csv")["datei"]) == ["5_p002_b_C_Chopin", "4_p001_a_A"]


def test_sampling_statistics(gen, synthetic_cache):
    from musgen.evaluation.sets import reference_excerpts
    from musgen.training.data import load_dataset

    ds = load_dataset(synthetic_cache, "test", gen.info, gen.spec, 64)
    ref, _ = reference_excerpts(ds, 8, 40, seed=0)
    table = hoer.sampling_statistics({"m": gen}, feature_table(ref, gen.info),
                                     {"bisher": {}, "top-p 1": {"top_p": 1.0}}, n=4, length=40)
    assert list(table["Modell"]) == ["echt", "m", "m"] and table["Überlappung"].between(0, 1).all()
    assert "Längste Pause (s)" in table and "Anteil Pause ≥ 3 s" in table


def test_normalize_wav(tmp_path):
    t = np.arange(44100) / 44100
    quiet = 0.01 * np.sin(2 * np.pi * 440 * t)
    path = write_wav(tmp_path / "a.wav", np.stack([quiet, quiet], axis=1), 44100)
    gain = normalize_wav(path, target_dbfs=-20.0)
    samples, rate = read_wav(path)
    assert rate == 44100 and samples.shape == (44100, 2) and gain > 0
    assert 20 * np.log10(np.sqrt(np.mean(samples ** 2))) == pytest.approx(-20.0, abs=0.1)
    loud = np.zeros(44100)
    loud[100] = 0.9  # a single click: the peak limit wins over the loudness target
    path = write_wav(tmp_path / "b.wav", loud, 44100)
    normalize_wav(path, target_dbfs=-20.0, peak_dbfs=-1.0)
    assert np.abs(read_wav(path)[0]).max() == pytest.approx(10 ** (-1 / 20), abs=1e-3)
    silent = write_wav(tmp_path / "c.wav", np.zeros(100), 44100)
    assert normalize_wav(silent) == 0.0


class FakeWidget:
    def __init__(self, *args, description="", children=None, **kwargs):
        self.description, self.children, self.value, self.handlers = description, children or args, "", []

    def on_click(self, handler):
        self.handlers.append(handler)

    def click(self):
        for handler in self.handlers:
            handler(self)

    def clear_output(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_rating_ui_with_stand_in_widgets(tmp_path, monkeypatch):
    shown = []
    widgets = types.SimpleNamespace(HTML=FakeWidget, Output=FakeWidget, Text=FakeWidget, Button=FakeWidget,
                                    Layout=lambda **_: None, VBox=lambda children: FakeWidget(children=children),
                                    HBox=lambda children: FakeWidget(children=children))
    display_mod = types.SimpleNamespace(display=shown.append, Audio=lambda filename, autoplay: ("audio", filename))
    monkeypatch.setitem(sys.modules, "ipywidgets", widgets)
    monkeypatch.setitem(sys.modules, "IPython", types.SimpleNamespace(display=display_mod))
    monkeypatch.setitem(sys.modules, "IPython.display", display_mod)
    (tmp_path / "proben").mkdir()
    for sid in ("p001", "p002"):
        (tmp_path / "proben" / f"{sid}.mp3").write_bytes(b"x")
    plan = pd.DataFrame({"id": ["p001", "p002"], "model": ["a", "b"], "setting": ["A", "C"],
                         "composer": ["", "Chopin"], "prompt": ["", "chopin_1"]})
    features = pd.DataFrame({"id": ["p001", "p002"], "model_from": [0.0, 9.6]})
    session = hoer.rating_ui(tmp_path, plan, features, blind=False)
    box = shown[0]
    header, buttons, comment = box.children[0], box.children[2].children, box.children[3]
    assert "Probe 1 von 2" in header.value and "Modell: a" in header.value
    comment.value = "ok"
    buttons[3].click()  # 4 · gefällt mir
    assert "die ersten 10 s sind echt" in header.value
    buttons[0].click()
    assert "Fertig" in header.value and session.progress() == (2, 2)
    assert hoer.load_ratings(tmp_path)["bewertung"].tolist() == [4, 1]
    assert ("audio", str(tmp_path / "proben" / "p002.mp3")) in shown


def test_rate_by_typing(tmp_path, monkeypatch):
    shown, cleared = [], []
    display_mod = types.SimpleNamespace(display=shown.append, clear_output=lambda wait=False: cleared.append(wait),
                                        Audio=lambda filename, autoplay: ("audio", filename))
    monkeypatch.setitem(sys.modules, "IPython", types.SimpleNamespace(display=display_mod))
    monkeypatch.setitem(sys.modules, "IPython.display", display_mod)
    (tmp_path / "proben").mkdir()
    for sid in ("p001", "p002", "p003"):
        (tmp_path / "proben" / f"{sid}.mp3").write_bytes(b"x")
    plan = pd.DataFrame({"id": ["p001", "p002", "p003"], "model": ["a", "b", "c"], "setting": ["A", "C", "A"],
                         "composer": ["", "Chopin", ""], "prompt": ["", "chopin_1", ""]})
    answers = iter(["4 schöner Anfang", "", "7", "2, zu wirr", "z", "", "5."])
    session = hoer.rate_by_typing(tmp_path, plan, None, ask=lambda _: next(answers))
    ratings = hoer.load_ratings(tmp_path).set_index("id")
    # p001: 4; p002 skipped; "7" rejected; p003: 2 with comment, then the skipped p002 comes back;
    # back to p001 (already rated), skip on to the unrated p002: 5; all rated, so it ends by itself
    assert ratings["bewertung"].to_dict() == {"p001": 4, "p003": 2, "p002": 5}
    assert ratings.loc["p001", "kommentar"] == "schöner Anfang" and ratings.loc["p003", "kommentar"] == "zu wirr"
    assert session.current() is None and len(cleared) >= 8
    assert ("audio", str(tmp_path / "proben" / "p002.mp3")) in shown
    again = hoer.rate_by_typing(tmp_path, plan, None, ask=lambda _: pytest.fail("nothing left to rate"))
    assert again.current() is None

    def stop(_):
        raise KeyboardInterrupt

    (tmp_path / "bewertungen.csv").unlink()
    assert hoer.rate_by_typing(tmp_path, plan, None, ask=stop).progress() == (0, 3)  # the stop button ends it
    paused = hoer.rate_by_typing(tmp_path, plan, None, ask=lambda _: "q")
    assert paused.progress() == (0, 3) and paused.current()["id"] == "p001"

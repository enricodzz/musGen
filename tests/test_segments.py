"""Segment conditions, source token, mixed caches and fine-tuning (the mix_v1 layout)."""

import json
import types

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import REPO, make_score, random_notes
from musgen.evaluation.metrics import fidelity
from musgen.evaluation.sets import model_excerpts
from musgen.inference import Generator
from musgen.model.generate import TSDGrammar, generate, generate_batch
from musgen.tokenization.tokenizer import build_tokenizer, encode, load_config
from musgen.training.conditions import DEFAULT_SOURCE, ConditionSpec
from musgen.training.data import (
    IGNORE,
    TIMESHIFT,
    BatchMaker,
    TokenInfo,
    WindowDataset,
    build_mixed_spec,
    composer_classes_by_hours,
    insert_controls,
    load_dataset,
    segment_features,
)
from musgen.training.train import load_run_config, train

SOURCES = ["ATEPP", "Aria-AMT", "MAESTRO"]


@pytest.fixture
def info(tsd_config_path):
    return TokenInfo(build_tokenizer(load_config(tsd_config_path)).vocab)


def seg_spec(info, segment_s=10.0, sources=SOURCES):
    return ConditionSpec(["Frédéric Chopin", "Johann Sebastian Bach", "OTHER"], [5.0, 10.0], [50.0, 70.0],
                         info.size, sources=list(sources), segment_s=segment_s)


# ---- condition spec ---------------------------------------------------------------------------
def test_segment_spec_layout_and_encoding(info):
    spec = seg_spec(info)
    names = spec.token_names()
    assert names[-4:] == ["SOURCE_ATEPP", "SOURCE_ARIA_AMT", "SOURCE_MAESTRO", "SOURCE_ANY"]
    assert spec.prefix_attributes == ("source", "composer") and spec.prefix_len == 2
    every = [spec.composer_token(i) for i in (0, 1, 2, None)] + [spec.density_token(i) for i in (0, 1, 2, None)]
    every += [spec.dynamics_token(i) for i in (0, 1, 2, None)] + [spec.source_token(i) for i in (0, 1, 2, None)]
    assert every == list(range(info.size, info.size + spec.n_tokens))
    maestro = SOURCES.index(DEFAULT_SOURCE)
    assert spec.encode({"composer": "chopin"}) == [spec.source_token(maestro), spec.composer_token(0)]
    assert spec.encode({"source": "aria-amt"})[0] == spec.source_token(1)
    assert spec.encode({"source": None})[0] == spec.source_token(None)
    assert spec.any_prefix() == [spec.source_token(maestro), spec.composer_token(None)]  # CFG keeps the style
    curve = {"density": ["niedrig", "hoch"], "dynamics": 1}  # three levels: niedrig, mittel, hoch
    assert spec.controls(curve, 0) == [spec.density_token(0), spec.dynamics_token(1)]
    assert spec.controls(curve, 5) == [spec.density_token(2), spec.dynamics_token(1)]  # last entry holds
    assert spec.controls({"dynamics": "ANY"}, 3) == [spec.density_token(None), spec.dynamics_token(None)]
    with pytest.raises(ValueError):
        spec.encode({"source": "Radio"})
    assert "Abschnitt von 10 s" in spec.describe() and "MAESTRO" in spec.describe()
    assert ConditionSpec.from_dict(spec.to_dict()) == spec
    old = ConditionSpec(["OTHER"], [1.0], [60.0], info.size).to_dict()
    del old["sources"], old["segment_s"]  # a checkpoint written before segments existed
    assert ConditionSpec.from_dict(old).prefix_len == 3


# ---- segments in token sequences --------------------------------------------------------------
def test_segment_features_and_insertion(info, tsd_config_path):
    vocab = build_tokenizer(load_config(tsd_config_path)).vocab
    ts, p60 = vocab["TimeShift_2.0.24"], vocab["Pitch_60"]  # TimeShift of 1 s at 120 BPM
    v_lo, v_hi, d = vocab["Velocity_31"], vocab["Velocity_95"], vocab["Duration_0.12.24"]
    note_lo, note_hi = [p60, v_lo, d], [p60, v_hi, d]
    # 3 s of single notes, then 1-s steps with two notes each: the 2-s segments start at 2 and 4 s
    ids = [info.bos_id] + note_lo + [ts] + note_lo + [ts] + note_hi + note_hi + [ts] + note_hi + note_hi + [ts] + note_hi
    f = segment_features(ids, info, 2.0)
    assert list(f["starts"]) == [ids.index(ts, ids.index(ts) + 1), len(ids) - 4] and list(f["segment"]) == [1, 2]
    np.testing.assert_allclose(f["span"], [2.0, 2.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(f["density"][:2], [1.0, 2.0])  # 2 notes / 2 s, 4 notes / 2 s
    assert f["velocity"][0] < 40 < f["velocity"][1]
    out = insert_controls(ids, f["starts"], f["segment"], {0: [900, 901], 1: [910, 911], 2: [920, 921]}, info.bos_id)
    assert list(out[:3]) == [info.bos_id, 900, 901]
    first, second = (int(np.flatnonzero(out == c)[0]) for c in (910, 920))
    assert out[first - 1] == ts and out[second - 1] == ts and len(out) == len(ids) + 6


def make_cache(root, name, tsd_config_path, pieces, splits=("train", "validation")):
    """A tiny cache; pieces: list of (composer, seconds, source or None)."""
    cfg = load_config(tsd_config_path)
    tok = build_tokenizer(cfg)
    out = root / name
    out.mkdir(parents=True)
    tok.save(out)
    (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rng = np.random.default_rng(len(name))
    for split in splits:
        ids, offsets, rows = [], [0], []
        for i, (composer, seconds, source) in enumerate(pieces):
            piece = encode(tok, make_score(random_notes(rng, seconds=seconds)))
            ids.extend(piece)
            offsets.append(len(ids))
            row = {"midi_filename": f"{split}_{i}.mid", "canonical_composer": composer, "canonical_title": f"P{i}",
                   "year": 2020, "duration": float(seconds), "n_tokens": len(piece), "n_notes": 0}
            if source is not None:
                row["source"] = source
            rows.append(row)
        (out / split).mkdir()
        np.save(out / split / "tokens.npy", np.array(ids, dtype=np.uint16))
        np.save(out / split / "offsets.npy", np.array(offsets, dtype=np.int64))
        pd.DataFrame(rows).to_csv(out / split / "pieces.csv", index=False)
    return out


@pytest.fixture
def two_caches(tmp_path, tsd_config_path):
    root = tmp_path / "cache"
    make_cache(root, "maestro", tsd_config_path, [("Frédéric Chopin", 40, None), ("Franz Liszt", 30, None),
                                                   ("Johann Sebastian Bach / Ferruccio Busoni", 30, None)])
    make_cache(root, "extra", tsd_config_path, [("Frédéric Chopin", 60, "Aria-AMT"), ("Erik Satie", 60, "ATEPP"),
                                                 ("Franz Liszt", 20, "Aria-AMT")])
    return root


def test_mixed_spec_composers_by_hours_and_sources(two_caches, info):
    pieces = pd.DataFrame({"canonical_composer": ["A", "A", "B", "C / D"], "duration": [3600.0, 1800.0, 600.0, 9e4]})
    assert composer_classes_by_hours(pieces, 1.0) == {"A": "A", "B": "OTHER", "C / D": "OTHER"}
    conditions = {"bins": 3, "min_composer_hours": 60 / 3600, "segment_s": 2.0, "sources": True}
    spec = build_mixed_spec([two_caches / "maestro", two_caches / "extra"], info, 128, conditions, n_samples=300)
    # Chopin 100 s, Satie 60 s, Liszt 50 s (< 60 s), the arrangement is OTHER
    assert spec.composers == ["Erik Satie", "Frédéric Chopin", "OTHER"]
    assert spec.sources == ["ATEPP", "Aria-AMT", "MAESTRO"] and spec.segment_s == 2.0
    assert len(spec.density_edges) == len(spec.dynamics_edges) == 2
    assert spec.density_edges[0] < spec.density_edges[1]


def test_segment_batches_controls_targets_dropout_and_mixing(two_caches, info):
    spec = seg_spec(info, segment_s=2.0)
    context = 256
    maestro = load_dataset(two_caches / "maestro", "train", info, spec, context)
    extra = load_dataset(two_caches / "extra", "train", info, spec, context)
    assert set(maestro.source_idx) == {SOURCES.index("MAESTRO")} and set(extra.source_idx) == {0, 1}
    maker = BatchMaker([maestro, extra], spec, context, cond_dropout={}, weights=[0.25, 0.75])
    x, y = maker.make(32, np.random.default_rng(0), train=False)
    assert x.shape == y.shape == (32, context)
    controls = set(range(spec.density_token(0), spec.dynamics_token(None) + 1))
    for row_x, row_y in zip(x, y):
        assert row_x[0] in {spec.source_token(i) for i in range(3)} and row_x[1] in range(spec.composer_token(0), spec.composer_token(None) + 1)
        at = [i for i, t in enumerate(row_x) if t in controls]
        assert len(at) >= 4  # at least two segments, two tokens each
        for i in at[2::2]:  # every later segment opens right after a TimeShift
            assert info.kind[row_x[i - 1]] == TIMESHIFT
        assert all(row_y[i - 1] == IGNORE for i in at)  # controls are never targets
    # labels of the first segment match the measured music
    music, piece = maestro.window(0)
    labels = maker.labels(music, piece, maestro)
    f = segment_features(music, info, 2.0)
    assert labels["density"][0] == spec.density_level(f["density"][0])
    assert labels["source"] == SOURCES.index("MAESTRO")
    # mixing follows the weights
    rng = np.random.default_rng(1)
    picks = [rng.choice(2, p=maker.weights) for _ in range(2000)]
    assert 0.2 < np.mean(np.array(picks) == 0) < 0.3
    # full dropout: ANY everywhere except the source; source dropout removes the source
    drop = BatchMaker(maestro, spec, context, cond_dropout={"all": 1.0})
    dx, _ = drop.make(4, np.random.default_rng(2))
    assert (dx[:, :2] == spec.any_prefix()).all()
    assert {int(t) for t in dx.ravel() if t in controls} == {spec.density_token(None), spec.dynamics_token(None)}
    no_source = BatchMaker(maestro, spec, context, cond_dropout={"source": 1.0})
    sx, _ = no_source.make(4, np.random.default_rng(3))
    assert (sx[:, 0] == spec.source_token(None)).all()


# ---- sampling with controls --------------------------------------------------------------------
class Recorder(torch.nn.Module):
    """Stand-in model with uniform logits that records every token it is fed (per row)."""

    def __init__(self, vocab_size, context):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.cfg = types.SimpleNamespace(context=context, vocab_size=vocab_size)
        self.fed = None

    def forward(self, idx, cache=None, use_cache=False):
        self.fed = idx.clone() if cache is None else torch.cat([self.fed, idx], dim=1)
        return torch.zeros(idx.shape[0], idx.shape[1], self.cfg.vocab_size), (0 if use_cache else None)


def check_controls(seq, start, spec, info, condition, any_controls=False):
    """Controls of segment k must follow the TimeShift that reaches segment k, nowhere else."""
    seg_ticks = info.segment_ticks(spec.segment_s)
    controls = set(range(spec.density_token(0), spec.dynamics_token(None) + 1))
    expect = lambda k: spec.control_ids(None, None) if any_controls else spec.controls(condition, k)  # noqa: E731
    assert seq[start:start + 2] == expect(0)
    ticks, segment, i, n_segments = 0, 0, start + 2, 1
    while i < len(seq):
        token = seq[i]
        assert token not in controls, f"unexpected control at {i}"
        if token < info.size:
            ticks += int(info.timeshift_ticks[token])
        i += 1
        if ticks // seg_ticks > segment:
            segment = ticks // seg_ticks
            if i < len(seq):
                assert seq[i:i + 2] == expect(segment)
                i += 2
                n_segments += 1
    return n_segments


def test_generate_inserts_controls_where_training_does(info):
    spec = seg_spec(info, segment_s=2.0)
    model = Recorder(512, context=4096)
    grammar = TSDGrammar(info, 512)
    condition = {"density": ["niedrig", "hoch"], "dynamics": "mittel"}
    kwargs = {"controls": lambda k: spec.controls(condition, k), "uncond_controls": lambda k: spec.control_ids(),
              "segment_ticks": info.segment_ticks(2.0), "ticks_per_token": info.timeshift_ticks.tolist()}
    out = generate(model, spec.encode(condition), 400, primer=[info.bos_id], grammar=grammar, cfg_scale=1.5,
                   uncond=spec.any_prefix(), seed=0, **kwargs)
    assert all(t < info.size for t in out) and len(out) == 400  # music only
    cond_row, uncond_row = model.fed[0].tolist(), model.fed[1].tolist()
    start = spec.prefix_len + 1  # after prefix and BOS
    assert check_controls(cond_row, start, spec, info, condition) >= 3
    check_controls(uncond_row, start, spec, info, condition, any_controls=True)
    assert [t for t in cond_row[start:] if t < info.size] == out  # the music it was fed is what it returned

    batch_model = Recorder(512, context=600)
    rows = generate_batch(batch_model, [spec.encode(condition)] * 3, 300, grammar, cfg_scale=1.5,
                          uncond=spec.any_prefix(), seed=1, eos_id=info.eos_id, **kwargs)
    assert [len(r) for r in rows] == [300] * 3
    for r in range(3):
        fed = batch_model.fed[r].tolist()
        assert check_controls(fed, spec.prefix_len, spec, info, condition) >= 3
        check_controls(batch_model.fed[r + 3].tolist(), spec.prefix_len, spec, info, condition, any_controls=True)


def test_train_mixed_finetune_generate_and_evaluate(two_caches, tmp_path):
    cfg = load_run_config(REPO / "configs" / "train" / "mix_smoke.json")
    cfg["data"] = [{"cache": "maestro", "weight": 0.3}, {"cache": "extra", "weight": 0.7}]
    cfg["validation"] = "maestro"
    cfg["model"].update(context=128, d_model=32, n_head=2, ffn_hidden=64)
    cfg["conditions"].update(min_composer_hours=60 / 3600, segment_s=2.0)
    cfg["train"].update(micro_batch=4, total_tokens=4 * 128 * 30, eval_every=15, eval_windows=8, log_every=10)
    runs = tmp_path / "runs"
    status = train(cfg, two_caches, runs / "mix", device="cpu", log=lambda *_: None)
    assert status["done"]
    gen = Generator.load(runs / "mix" / "best.pt", device="cpu")
    assert gen.spec.segmented and gen.spec.sources == ["ATEPP", "Aria-AMT", "MAESTRO"]
    assert "Frédéric Chopin" in gen.spec.composers

    ft = json.loads(json.dumps(cfg))
    ft.update(name="mix_ft", init_from="mix", data=[{"cache": "maestro", "weight": 1.0}])
    ft["train"].update(total_tokens=4 * 128 * 1, lr=0.0, warmup_steps=1, eval_every=1)
    messages = []
    train(ft, two_caches, runs / "mix_ft", device="cpu", log=messages.append)
    assert any("Starte mit den Gewichten" in m for m in messages)
    tuned = torch.load(runs / "mix_ft" / "last.pt", map_location="cpu", weights_only=True)
    start = torch.load(runs / "mix" / "best.pt", map_location="cpu", weights_only=True)
    assert tuned["spec"] == start["spec"]
    assert all(torch.equal(tuned["model"][k], start["model"][k]) for k in start["model"])  # lr 0: unchanged

    tokens, score = gen.piece({"composer": "Chopin", "dynamics": ["sehr niedrig", "sehr hoch"]}, seconds=6,
                              seed=0, cfg_scale=1.5)
    assert score.note_num() > 0
    stats = gen.measure(tokens)
    assert "density_levels" in stats and len(stats["dynamics_levels"]) >= 1
    excerpts = model_excerpts(gen, 3, 60, {"density": "mittel"}, cfg_scale=1.5)
    assert len(excerpts) == 3 and all(0 < len(e) <= 60 for e in excerpts)
    table = fidelity(gen, "dynamics", n_per_level=2, length=100, cfg_scale=1.5)
    assert set(table.columns) == {"Merkmal", "angefordert", "gemessen"} and len(table) > 0


def test_music_primer_gets_its_controls_like_training(info, tsd_config_path):
    spec = seg_spec(info, segment_s=2.0)
    grammar = TSDGrammar(info, 512)
    tok = build_tokenizer(load_config(tsd_config_path))
    prompt = encode(tok, make_score(random_notes(np.random.default_rng(1), seconds=7.0)))
    condition = {"density": ["niedrig", "mittel", "hoch"], "dynamics": "mittel"}
    kwargs = {"controls": lambda k: spec.controls(condition, k), "uncond_controls": lambda k: spec.control_ids(),
              "segment_ticks": info.segment_ticks(2.0), "ticks_per_token": info.timeshift_ticks.tolist()}
    model = Recorder(512, context=4096)
    out = generate(model, spec.encode(condition), 200, primer=[info.bos_id] + prompt, grammar=grammar,
                   cfg_scale=1.5, uncond=spec.any_prefix(), seed=0, **kwargs)
    start = spec.prefix_len + 1  # after prefix and BOS
    cond_row = model.fed[0].tolist()
    assert check_controls(cond_row, start, spec, info, condition) >= 5  # the prompt spans 4 segments
    check_controls(model.fed[1].tolist(), start, spec, info, condition, any_controls=True)
    assert [t for t in cond_row[start:] if t < info.size] == prompt + out

    batch_model = Recorder(512, context=1200)
    rows = generate_batch(batch_model, [spec.encode(condition)] * 2, 100, grammar, primer=[info.bos_id] + prompt,
                          seed=1, **kwargs)
    for r in range(2):
        fed = batch_model.fed[r].tolist()
        check_controls(fed, start, spec, info, condition)
        fed_music = [t for t in fed[start:] if t < info.size]  # the last sampled token is never fed
        assert fed_music[:len(prompt) + len(rows[r]) - 1] == prompt + rows[r][:-1]


def test_window_after_a_cut_looks_like_a_training_window(info):
    spec = seg_spec(info, segment_s=1.0)
    grammar = TSDGrammar(info, 512)
    condition = {"density": "mittel", "dynamics": "hoch"}  # constant, so every segment has the same controls
    kwargs = {"controls": lambda k: spec.controls(condition, k), "uncond_controls": lambda k: spec.control_ids(),
              "segment_ticks": info.segment_ticks(1.0), "ticks_per_token": info.timeshift_ticks.tolist()}
    model = Recorder(512, context=150)
    out = generate(model, spec.encode(condition), 600, primer=[info.bos_id], grammar=grammar, seed=2, **kwargs)
    window = model.fed[0].tolist()  # everything fed since the last prefill (= the last cut)
    P = spec.prefix_len
    assert window[:P] == spec.encode(condition) and len(window) <= 150
    assert info.kind[window[P + 2]] == TIMESHIFT  # the window opens with controls, then a TimeShift
    check_controls(window, P, spec, info, condition)  # segments counted from the window start
    music = [t for t in window[P:] if t < info.size]
    assert len(music) < len(out) and music == out[-len(music):]


def test_layout_uses_the_piece_segment_of_each_window_segment():
    from musgen.model.generate import _layout

    music = [7, 7, 7, 7]  # each "token" moves 60 ticks; the window starts at tick 230 of the piece
    after = [230 + 60 * (i + 1) for i in range(len(music))]
    cols, segment = _layout([], music, after, 0, 230, 100, lambda k: [1000 + k], lambda k: [2000 + k])
    # window segment 0 covers ticks 230-330 (middle 280: piece segment 2), segment 1 -> 3, segment 2 -> 4
    assert cols == [(1002, 2002), (7, 7), (7, 7), (1003, 2003), (7, 7), (7, 7), (1004, 2004)] and segment == 2
    cols, _ = _layout([5], music, [60 * (i + 1) for i in range(4)], 0, 0, 100, lambda k: [1000 + k], lambda k: [9])
    assert cols == [(5, 5), (1000, 9), (7, 7), (7, 7), (1001, 9), (7, 7), (7, 7), (1002, 9)]  # origin 0: segment k

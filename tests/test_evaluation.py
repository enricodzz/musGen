import numpy as np
import pandas as pd
import pytest
import torch

from conftest import make_score
from musgen.evaluation.metrics import (
    FEATURES,
    compare_features,
    excerpt_features,
    feature_table,
    fidelity,
    frechet_distance,
    loss_by_kind,
    overlap_and_kld,
)
from musgen.evaluation.probe import ComposerProbe, composer_fidelity, embed
from musgen.evaluation.sets import model_excerpts, reference_excerpts, write_midi
from musgen.inference import Generator
from musgen.model.generate import TSDGrammar, generate_batch
from musgen.model.gpt import GPT, GPTConfig
from musgen.tokenization.tokenizer import build_tokenizer, encode, load_config
from musgen.training.data import DURATION, PITCH, TIMESHIFT, VELOCITY, BatchMaker, TokenInfo, build_spec, load_dataset
from musgen.training.train import pad_vocab


@pytest.fixture
def tok(tsd_config_path):
    return build_tokenizer(load_config(tsd_config_path))


@pytest.fixture
def setup(synthetic_cache, tok):
    """A tiny untrained model with a real condition spec built from the synthetic cache."""
    info = TokenInfo(tok.vocab)
    spec = build_spec(synthetic_cache, info, 64, n_samples=200)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=pad_vocab(info.size + spec.n_tokens), context=64, n_layer=1, n_head=2,
                          d_model=32, ffn_hidden=64, dropout=0.0))
    gen = Generator(model.eval(), spec, info, tok, TSDGrammar(info, model.cfg.vocab_size), step=0)
    return gen


def assert_tsd_grammar(info, rows):
    for row in rows:
        kinds = info.kind[np.asarray(row)]
        assert kinds[0] in (TIMESHIFT, PITCH)
        for a, b in zip(kinds[:-1], kinds[1:]):
            assert (a == PITCH) == (b == VELOCITY)
            assert (a == VELOCITY) == (b == DURATION)


@pytest.mark.parametrize("cfg_scale", [1.0, 1.5])
def test_generate_batch_follows_grammar(setup, cfg_scale):
    gen = setup
    conds = [gen.spec.encode({"composer": "Chopin"}), gen.spec.encode({"density": 0})]
    rows = generate_batch(gen.model, conds, 40, gen.grammar, cfg_scale=cfg_scale, uncond=gen.spec.any_prefix(),
                          eos_id=gen.info.eos_id, seed=0)
    assert len(rows) == 2 and all(len(r) == 40 for r in rows)
    assert all(t < gen.info.size and t != gen.info.eos_id for r in rows for t in r)
    assert_tsd_grammar(gen.info, rows)
    again = generate_batch(gen.model, conds, 40, gen.grammar, cfg_scale=cfg_scale, uncond=gen.spec.any_prefix(),
                           eos_id=gen.info.eos_id, seed=0)
    assert again == rows  # reproducible with a seed
    with pytest.raises(ValueError):
        generate_batch(gen.model, conds, 62, gen.grammar)  # 3 + 62 > context 64


def test_hidden_states_feed_the_head():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, context=32, n_layer=2, n_head=2, d_model=32, ffn_hidden=64, dropout=0.0)).eval()
    x = torch.randint(0, 64, (2, 16))
    assert torch.allclose(model.head(model.hidden(x)), model(x)[0], atol=1e-6)


def test_reference_and_model_excerpts(setup, synthetic_cache, tmp_path):
    gen = setup
    ds = load_dataset(synthetic_cache, "test", gen.info, gen.spec, 64)
    excerpts, composers = reference_excerpts(ds, 12, 40, seed=0)
    assert len(excerpts) == 12 and all(len(e) == 40 for e in excerpts)
    assert all(gen.info.kind[e[0]] == TIMESHIFT for e in excerpts)
    chopin = gen.spec.composer_index("Chopin")
    only, labels = reference_excerpts(ds, 5, 40, composer=chopin)
    assert (labels == chopin).all() and len(only) == 5
    empty, no_labels = reference_excerpts(ds, 5, 10 ** 6)  # no piece is that long
    assert empty == [] and len(no_labels) == 0

    made = model_excerpts(gen, 5, 30, {"composer": "Chopin"}, batch_size=2, cfg_scale=1.5, seed=1)
    assert len(made) == 5 and all(len(m) == 30 for m in made)
    assert_tsd_grammar(gen.info, made)
    folder = write_midi(excerpts[:3], gen.tokenizer, gen.info, tmp_path / "midi", "echt")
    assert sorted(p.name for p in folder.iterdir()) == ["echt_0000.mid", "echt_0001.mid", "echt_0002.mid"]


def test_features_of_a_known_excerpt(tok):
    info = TokenInfo(tok.vocab)
    # 120 BPM, 480 tpq: 960 ticks per second. Onsets at 0, 0.5, 1.0, 1.5 s; the first two are 2-note chords.
    notes = [(0, 480, 60, 64), (0, 480, 64, 64), (480, 480, 67, 64), (480, 480, 72, 64),
             (960, 240, 62, 64), (1440, 240, 65, 64)]
    f = excerpt_features(encode(tok, make_score(notes)), info)
    assert f["density"] == pytest.approx(6 / 1.5)
    assert f["chord_share"] == pytest.approx(0.5)
    assert f["ioi_mean"] == pytest.approx(0.5)
    assert f["pitch_range"] == 12 and f["pitch_mean"] == pytest.approx(65.0)
    assert f["polyphony"] == pytest.approx((2 + 2 + 1 + 1) / 4)
    assert f["duration_median"] == pytest.approx(0.5)
    assert f["pause_max"] == pytest.approx(0.25)  # the note at 1.0 s ends at 1.25 s, the next starts at 1.5 s
    assert f["velocity_std"] == 0 and abs(f["velocity_mean"] - 64) <= 4
    assert np.isnan(excerpt_features([], info)["density"])
    table = feature_table([encode(tok, make_score(notes))] * 3, info)
    assert list(table.columns) == list(FEATURES) and len(table) == 3


def test_distribution_overlap_and_frechet_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=400)
    same, kld = overlap_and_kld(a, a)
    assert same == pytest.approx(1.0) and kld == pytest.approx(0.0, abs=1e-9)
    far, _ = overlap_and_kld(a, a + 20)
    assert far < 0.01
    ref = pd.DataFrame({name: rng.normal(size=50) for name in FEATURES})
    gen = pd.DataFrame({name: rng.normal(1, 1, size=50) for name in FEATURES})
    table = compare_features(ref, gen)
    assert len(table) == len(FEATURES) and table["Überlappung"].between(0, 1).all()

    x = rng.normal(size=(500, 4))
    assert frechet_distance(x, x) == pytest.approx(0.0, abs=1e-6)
    assert frechet_distance(x, x + [3, 0, 0, 0]) == pytest.approx(9.0, rel=1e-6)
    assert frechet_distance(x, x * 2, shrinkage=0.5) > 0


def test_loss_by_kind_fidelity_and_probe(setup, synthetic_cache):
    gen = setup
    ds = load_dataset(synthetic_cache, "validation", gen.info, gen.spec, 64)
    losses = loss_by_kind(gen.model, BatchMaker(ds, gen.spec, 64), n_windows=6, batch_size=4)
    assert {"TimeShift", "Pitch", "Velocity", "Duration", "gesamt"} <= set(losses)
    assert all(np.isfinite(v) and v > 0 for v in losses.values())
    untrained = np.log(gen.model.cfg.vocab_size)
    assert abs(losses["gesamt"] - untrained) < 1.0  # an untrained model guesses roughly uniformly

    table = fidelity(gen, "density", n_per_level=2, length=20, batch_size=4)
    assert len(table) == gen.spec.n_density * 2 and table["gemessen"].between(0, gen.spec.n_density - 1).all()
    with pytest.raises(ValueError):
        fidelity(gen, "tempo", 1, 10)

    rng = np.random.default_rng(0)
    labels = gen.spec.composers
    y = np.repeat(np.arange(len(labels)), 30)
    X = rng.normal(size=(len(y), 8)) + 4 * np.eye(len(labels), 8)[y]  # separable clusters
    probe = ComposerProbe(labels).fit(X, y)
    assert (probe.predict(X) == y).mean() > 0.95
    assert probe.predict_proba(X).sum(axis=1) == pytest.approx(np.ones(len(y)))

    excerpts, _ = reference_excerpts(ds, 4, 30)
    features = embed(gen.model, excerpts, gen.spec.any_prefix())
    assert features.shape == (4, gen.model.cfg.d_model)
    model_probe = ComposerProbe(labels).fit(np.tile(features, (len(labels), 1)), np.repeat(np.arange(len(labels)), 4))
    result = composer_fidelity(gen, model_probe, gen.model, gen.spec.any_prefix(), n_per_composer=2, length=30,
                               batch_size=4)
    named = [c for c in labels if c != "OTHER"]
    assert len(result) == len(named) and result["erkannt"].between(0, 1).all()

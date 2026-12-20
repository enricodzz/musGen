import json

import numpy as np
import pytest

from conftest import REPO, make_score, random_notes
from musgen.inference import Generator
from musgen.tokenization.tokenizer import build_tokenizer, encode, load_config
from musgen.training.conditions import ConditionSpec
from musgen.training.data import (
    DURATION,
    IGNORE,
    PITCH,
    TIMESHIFT,
    VELOCITY,
    BatchMaker,
    TokenInfo,
    WindowDataset,
)
from musgen.training.train import load_run_config, train


@pytest.fixture
def info(tsd_config_path):
    return TokenInfo(build_tokenizer(load_config(tsd_config_path)).vocab)


def test_token_info_and_lookup_tables(info, tsd_config_path):
    vocab = build_tokenizer(load_config(tsd_config_path)).vocab
    assert info.sec_per_tick == pytest.approx(0.5 / 24)
    assert info.ticks[vocab["TimeShift_1.0.24"]] == 24
    assert info.ticks[vocab["Duration_4.2.4"]] == 4 * 24 + 2 * 6
    assert info.transpose_lut(2)[vocab["Pitch_60"]] == vocab["Pitch_62"]
    top = info.velocity_ids[-1]
    assert info.velocity_lut(2)[top] == top  # clipped at the loudest bin
    for factor in (0.95, 1.05):
        lut = info.stretch_lut(factor)
        assert (info.kind[lut] == info.kind).all()  # types never change
    assert (info.stretch_lut(1.0) == np.arange(info.size)).all()
    assert info.stretch_lut(1.05)[vocab["TimeShift_1.0.24"]] == vocab["TimeShift_1.1.24"]  # 24 -> 25.2 -> 25 ticks


def make_spec(info):
    return ConditionSpec(["Frédéric Chopin", "Johann Sebastian Bach", "OTHER"], [5.0, 10.0], [50.0, 70.0], info.size)


def test_condition_spec_encoding(info):
    spec = make_spec(info)
    ids = spec.token_names()
    assert len(ids) == spec.n_tokens == 4 + 4 + 4
    every = [spec.composer_token(i) for i in (0, 1, 2, None)]
    every += [spec.density_token(i) for i in (0, 1, 2, None)]
    every += [spec.dynamics_token(i) for i in (0, 1, 2, None)]
    assert every == list(range(info.size, info.size + spec.n_tokens))
    assert spec.encode({"composer": "chopin", "density": "hoch", "dynamics": 0}) == spec.prefix_ids(0, 2, 0)
    assert spec.encode({"composer": "Bach"}) == spec.prefix_ids(1, None, None)
    assert spec.encode(None) == spec.any_prefix()
    assert spec.density_level(4.9) == 0 and spec.density_level(5.0) == 1 and spec.density_level(99) == 2
    with pytest.raises(ValueError):
        spec.encode({"tempo": "fast"})
    assert ConditionSpec.from_dict(spec.to_dict()) == spec
    assert "Noten/s" in spec.describe()


def tiny_dataset(info, tsd_config_path, music_len, n_pieces=3):
    tok = build_tokenizer(load_config(tsd_config_path))
    rng = np.random.default_rng(0)
    ids, offsets = [], [0]
    for _ in range(n_pieces):
        ids.extend(encode(tok, make_score(random_notes(rng, seconds=20))))
        offsets.append(len(ids))
    return WindowDataset(np.array(ids, np.uint16), np.array(offsets), np.array([0, 1, -1]), info, music_len)


def test_batches_prefix_targets_and_labels(info, tsd_config_path):
    spec = make_spec(info)
    context = 128
    ds = tiny_dataset(info, tsd_config_path, music_len=context + 1 - spec.prefix_len)
    maker = BatchMaker(ds, spec, context, augment={"transpose": 3, "velocity_shift": 2, "stretch": [0.95, 1.05]},
                       cond_dropout={"all": 0.0, "each": 0.0})
    x, y = maker.make(16, np.random.default_rng(0))
    assert x.shape == y.shape == (16, context)
    assert (x[:, :3] >= spec.base_id).all()  # condition prefix
    assert (y[:, :2] == IGNORE).all()  # condition tokens are never targets
    assert (y[:, 2:] != info.bos_id).all()
    kinds = info.kind[np.where(y >= 0, y, 0)]
    assert ((kinds == PITCH) | (kinds == TIMESHIFT) | (kinds == VELOCITY) | (kinds == DURATION) | (y < 0)
            | (y == info.eos_id)).all()
    # labels are measured on the (augmented) window itself
    ux, _ = maker.make(4, np.random.default_rng(1), train=False)
    music = ux[0, 3:]
    music = music[music != info.pad_id]
    composer, density, dynamics = maker.labels(music, int(ds.owners[0]))
    _, d, v = info.features(music)
    assert ux[0, 1] == spec.density_token(spec.density_level(d))
    assert ux[0, 2] == spec.dynamics_token(spec.dynamics_level(v))
    # unconditioned batches and full dropout give the ANY prefix
    ax, _ = maker.make(4, np.random.default_rng(1), train=False, conditioned=False)
    assert (ax[:, :3] == spec.any_prefix()).all()
    drop_all = BatchMaker(ds, spec, context, cond_dropout={"all": 1.0})
    dx, _ = drop_all.make(4, np.random.default_rng(2))
    assert (dx[:, :3] == spec.any_prefix()).all()


def test_train_resume_and_generate(synthetic_cache, tmp_path):
    cfg = load_run_config(REPO / "configs" / "train" / "smoke.json")
    cfg["model"].update(context=64, d_model=32, n_head=2, ffn_hidden=64)
    cfg["train"].update(micro_batch=4, total_tokens=4 * 64 * 40, eval_every=20, eval_windows=8, log_every=10)
    run = tmp_path / "run"
    status = train(cfg, synthetic_cache, run, device="cpu", log=lambda *_: None)
    assert status["done"] and status["step"] == 40
    assert (run / "last.pt").exists() and (run / "best.pt").exists()
    log = (run / "log.csv").read_text().splitlines()
    first, last = float(log[1].split(",")[4]), float(log[-1].split(",")[4])
    assert last < first < np.log(448) + 0.5  # it learns something

    cfg["train"]["total_tokens"] = 4 * 64 * 60  # extend the run: resumes at step 40
    messages = []
    status = train(cfg, synthetic_cache, run, device="cpu", log=messages.append)
    assert status["step"] == 60 and any("Fortsetzen ab Schritt 40" in m for m in messages)
    assert json.loads((run / "config.json").read_text())["name"] == "smoke"

    gen = Generator.load(run / "best.pt", device="cpu")
    assert gen.conditional and gen.run_cfg["name"] == "smoke"  # the run config travels with best.pt
    cfg["conditions"]["dropout"] = {"all": 1.0, "each": 0.0}
    assert not Generator(gen.model, gen.spec, gen.info, gen.tokenizer, gen.grammar, 0, cfg).conditional
    tokens, score = gen.piece({"composer": "Chopin", "density": "mittel"}, seconds=5, seed=0, cfg_scale=1.5)
    assert len(tokens) > 0 and score.note_num() > 0
    stats = gen.measure(tokens)
    assert set(stats) == {"notes", "density", "density_level", "dynamics", "dynamics_level"}

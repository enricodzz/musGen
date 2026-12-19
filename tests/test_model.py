import numpy as np
import pytest
import torch

from musgen.model.generate import TSDGrammar, generate
from musgen.model.gpt import GPT, GPTConfig
from musgen.tokenization.tokenizer import build_tokenizer, load_config
from musgen.training.data import DURATION, PITCH, TIMESHIFT, VELOCITY, TokenInfo
from musgen.training.train import pad_vocab


def tiny(vocab=64, context=32):
    return GPT(GPTConfig(vocab_size=vocab, context=context, n_layer=2, n_head=2, d_model=32,
                         ffn_hidden=64, dropout=0.0))


def test_forward_shape_and_causality():
    torch.manual_seed(0)
    model = tiny().eval()
    x = torch.randint(0, 64, (2, 16))
    logits, _ = model(x)
    assert logits.shape == (2, 16, 64)
    changed = x.clone()
    changed[:, 10:] = (changed[:, 10:] + 1) % 64
    logits2, _ = model(changed)
    assert torch.allclose(logits[:, :10], logits2[:, :10], atol=1e-5)  # the future does not leak


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = tiny().eval()
    x = torch.randint(0, 64, (2, 20))
    full, _ = model(x)
    logits, cache = model(x[:, :5], use_cache=True)
    steps = [logits[:, -1]]
    for i in range(5, 20):
        logits, cache = model(x[:, i:i + 1], cache=cache, use_cache=True)
        steps.append(logits[:, -1])
    assert torch.allclose(torch.stack(steps, dim=1), full[:, 4:20], atol=1e-4)


def test_context_limit():
    with pytest.raises(ValueError):
        tiny(context=8)(torch.zeros(1, 9, dtype=torch.long))


@pytest.mark.parametrize("cfg_scale", [1.0, 1.5])
def test_generation_follows_tsd_grammar_and_slides(tsd_config_path, cfg_scale):
    tok = build_tokenizer(load_config(tsd_config_path))
    info = TokenInfo(tok.vocab)
    vocab = pad_vocab(info.size + 30)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=vocab, context=64, n_layer=1, n_head=2, d_model=32, ffn_hidden=64, dropout=0.0))
    cond, uncond = [info.size, info.size + 1, info.size + 2], [info.size + 3] * 3
    out = generate(model, cond, 300, primer=[info.bos_id], grammar=TSDGrammar(info, vocab), seed=0,
                   cfg_scale=cfg_scale, uncond=uncond,
                   timeshift_ids=set(np.flatnonzero(info.kind == TIMESHIFT).tolist()))
    assert len(out) == 300  # far beyond the context of 64: the window slid several times
    assert all(t < info.size for t in out)  # never condition or padding tokens
    kinds = info.kind[np.array(out)]
    for a, b in zip(kinds[:-1], kinds[1:]):
        assert (a == PITCH) == (b == VELOCITY)
        assert (a == VELOCITY) == (b == DURATION)
    music = [t for t in out if t != info.eos_id]
    assert tok.decode([music]).note_num() > 0


def test_generation_stops_after_seconds(tsd_config_path):
    tok = build_tokenizer(load_config(tsd_config_path))
    info = TokenInfo(tok.vocab)
    vocab = pad_vocab(info.size + 30)
    model = GPT(GPTConfig(vocab_size=vocab, context=128, n_layer=1, n_head=2, d_model=32, ffn_hidden=64, dropout=0.0))
    seconds = (info.ticks * (info.kind == TIMESHIFT) * info.sec_per_tick).tolist()
    out = generate(model, [info.size] * 3, 5000, primer=[info.bos_id], grammar=TSDGrammar(info, vocab), seed=1,
                   stop_seconds=4.0, seconds_per_token=seconds)
    assert sum(seconds[t] for t in out) < 4.0

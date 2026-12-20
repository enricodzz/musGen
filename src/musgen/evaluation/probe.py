"""Composer probe: a linear classifier on the hidden states of a frozen model.

It is trained on real MAESTRO excerpts and then asked which composer a generated excerpt sounds
like. Its accuracy on real test excerpts is the ceiling for generated music. A model that never
saw composer tokens (``baseline_v1``) makes a neutral feature extractor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..data.maestro import OTHER, composer_slug
from .sets import model_excerpts


@torch.no_grad()
def embed(model, excerpts: list[np.ndarray], prefix: list[int], batch_size: int = 32) -> np.ndarray:
    """Mean final hidden state over the music positions of each excerpt (all of equal length)."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(excerpts), batch_size):
        music = torch.from_numpy(np.stack(excerpts[i:i + batch_size]).astype(np.int64))
        x = torch.cat([torch.tensor(prefix, dtype=torch.long).expand(len(music), -1), music], dim=1).to(device)
        out.append(model.hidden(x)[:, len(prefix):].float().mean(dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.cfg.d_model), np.float32)


def short_name(label: str) -> str:
    return "Andere" if label == OTHER else composer_slug(label).title()


class ComposerProbe:
    """Multinomial logistic regression (standardised features, L2 penalty, L-BFGS)."""

    def __init__(self, labels: list[str], weight_decay: float = 1e-3):
        self.labels = list(labels)
        self.weight_decay = weight_decay

    def fit(self, X: np.ndarray, y: np.ndarray, steps: int = 200) -> "ComposerProbe":
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mean) / self.std
        W = torch.zeros(Z.shape[1], len(self.labels), requires_grad=True)
        b = torch.zeros(len(self.labels), requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Z @ W + b, y) + self.weight_decay * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.W, self.b = W.detach(), b.detach()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = (torch.as_tensor(X, dtype=torch.float32) - self.mean) / self.std
        return torch.softmax(Z @ self.W + self.b, dim=-1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def composer_fidelity(gen, probe: ComposerProbe, probe_model, probe_prefix: list[int], n_per_composer: int,
                      length: int, cfg_scale: float = 1.5, batch_size: int = 64, temperature: float = 1.0,
                      top_p: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """For each named composer: generate excerpts with that composer as the only condition and
    count how often the probe recognises the composer. ``häufigster`` is the probe's top answer."""
    rows = []
    for i, label in enumerate(gen.spec.composers):
        if label == OTHER or label not in probe.labels:
            continue
        excerpts = model_excerpts(gen, n_per_composer, length, {"composer": label}, batch_size=batch_size,
                                  temperature=temperature, top_p=top_p, cfg_scale=cfg_scale, seed=seed + i)
        pred = probe.predict(embed(probe_model, excerpts, probe_prefix))
        target = probe.labels.index(label)
        top = np.bincount(pred, minlength=len(probe.labels)).argmax()
        rows.append({"Komponist": short_name(label), "erkannt": float((pred == target).mean()),
                     "häufigster": short_name(probe.labels[top])})
    return pd.DataFrame(rows)

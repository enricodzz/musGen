"""Load a trained checkpoint and generate pieces from a condition dict."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import miditok
import numpy as np
import torch
from symusic import Score

from .model.generate import TSDGrammar, generate
from .model.gpt import GPT, GPTConfig
from .training.conditions import ConditionSpec
from .training.data import TIMESHIFT, TokenInfo


@dataclass
class Generator:
    model: GPT
    spec: ConditionSpec
    info: TokenInfo
    tokenizer: miditok.MusicTokenizer
    grammar: TSDGrammar
    step: int
    run_cfg: dict | None = None

    @property
    def conditional(self) -> bool:
        """Trained with real conditions (the baseline only ever saw the ANY prefix)."""
        dropout = ((self.run_cfg or {}).get("conditions") or {}).get("dropout") or {}
        return dropout.get("all", 0.0) < 1.0

    @classmethod
    def load(cls, checkpoint: str | Path, device=None) -> "Generator":
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = GPT(GPTConfig(**ckpt["gpt_cfg"]))
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            path.write_text(ckpt["tokenizer_json"], encoding="utf-8")
            name = json.loads(ckpt["tokenizer_json"]).get("tokenization", "TSD")
            tokenizer = getattr(miditok, name)(params=path)
        info = TokenInfo(tokenizer.vocab)
        return cls(model, ConditionSpec.from_dict(ckpt["spec"]), info, tokenizer,
                   TSDGrammar(info, model.cfg.vocab_size, device), ckpt["step"], ckpt.get("run_cfg"))

    def piece(self, condition: dict | None = None, seconds: float = 30.0, temperature: float = 1.0,
              top_p: float = 0.95, cfg_scale: float = 1.0, seed: int | None = None,
              max_tokens: int | None = None) -> tuple[list[int], Score]:
        """Generate a piece from the beginning (BOS) and stop after about ``seconds``."""
        cond = self.spec.encode(condition)
        tokens = generate(
            self.model, cond, max_new_tokens=max_tokens or int(seconds * 80) + 200, primer=[self.info.bos_id],
            grammar=self.grammar, temperature=temperature, top_p=top_p, cfg_scale=cfg_scale,
            uncond=self.spec.any_prefix(), eos_id=self.info.eos_id, seed=seed,
            timeshift_ids=set(np.flatnonzero(self.info.kind == TIMESHIFT).tolist()),
            stop_seconds=seconds, seconds_per_token=(self.info.ticks * (self.info.kind == TIMESHIFT)
                                                     * self.info.sec_per_tick).tolist(),
        )
        return tokens, self.to_score(tokens)

    def to_score(self, tokens: list[int]) -> Score:
        music = [t for t in tokens if t < self.info.size and t not in (self.info.pad_id, self.info.bos_id, self.info.eos_id)]
        return self.tokenizer.decode([music])

    def measure(self, tokens: list[int]) -> dict:
        """Notes, density and dynamics of generated tokens, plus the level they fall into."""
        ids = np.array([t for t in tokens if t < self.info.size], dtype=np.int64)
        n, density, velocity = self.info.features(ids)
        return {
            "notes": n,
            "density": round(density, 2),
            "density_level": self.spec.density_level(density) if n >= 2 else None,
            "dynamics": round(velocity, 1),
            "dynamics_level": self.spec.dynamics_level(velocity) if n >= 1 else None,
        }

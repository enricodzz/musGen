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

from .model.generate import SilenceLimit, TSDGrammar, generate
from .model.gpt import GPT, GPTConfig
from .training.conditions import ConditionSpec
from .training.data import TIMESHIFT, TokenInfo, segment_features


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

    def control_kwargs(self, condition: dict | None) -> dict:
        """Arguments for the samplers that insert segment controls (empty for window-layout models)."""
        if not self.spec.segmented:
            return {}
        self.spec.controls(condition, 0)  # check the condition before sampling starts
        return {"controls": lambda k: self.spec.controls(condition, k),
                "uncond_controls": lambda k: self.spec.control_ids(None, None),
                "segment_ticks": self.info.segment_ticks(self.spec.segment_s),
                "ticks_per_token": self.info.timeshift_ticks.tolist()}

    def silence_limit(self, max_seconds: float | None) -> SilenceLimit | None:
        """Sampler option that keeps silences (no note sounding) below ``max_seconds``; None = off."""
        if max_seconds is None:
            return None
        return SilenceLimit(self.info, max_seconds, self.model.cfg.vocab_size, next(self.model.parameters()).device)

    def piece(self, condition: dict | None = None, seconds: float = 30.0, temperature: float = 1.0,
              top_p: float = 0.95, cfg_scale: float = 1.0, seed: int | None = None,
              max_tokens: int | None = None, prompt: list[int] | None = None,
              max_silence: float | None = None) -> tuple[list[int], Score]:
        """Generate a piece from the beginning (BOS) and stop after about ``seconds``.

        Segment-layout models accept a list of levels for density and dynamics, one per segment
        of ``spec.segment_s`` seconds, e.g. ``{"dynamics": ["sehr niedrig", "mittel", "sehr hoch"]}``.
        ``prompt``: music tokens the piece opens with (e.g. the start of a real piece); the model
        continues them for ``seconds``, and the returned tokens and score include the prompt.
        ``max_silence``: longest stretch in seconds without a sounding note (None = no limit).
        """
        cond = self.spec.encode(condition)
        prompt = [int(t) for t in (prompt or [])]
        tokens = generate(
            self.model, cond, max_new_tokens=max_tokens or int(seconds * 80) + 200, primer=[self.info.bos_id] + prompt,
            grammar=self.grammar, temperature=temperature, top_p=top_p, cfg_scale=cfg_scale,
            uncond=self.spec.any_prefix(), eos_id=self.info.eos_id, seed=seed,
            timeshift_ids=set(np.flatnonzero(self.info.kind == TIMESHIFT).tolist()),
            stop_seconds=seconds, seconds_per_token=(self.info.ticks * (self.info.kind == TIMESHIFT)
                                                     * self.info.sec_per_tick).tolist(),
            silence=self.silence_limit(max_silence), **self.control_kwargs(condition),
        )
        tokens = prompt + tokens
        return tokens, self.to_score(tokens)

    def to_score(self, tokens: list[int]) -> Score:
        music = [t for t in tokens if t < self.info.size and t not in (self.info.pad_id, self.info.bos_id, self.info.eos_id)]
        return self.tokenizer.decode([music])

    def measure(self, tokens: list[int]) -> dict:
        """Notes, density and dynamics of generated tokens, plus the level they fall into.

        For segment-layout models also the measured levels per segment (``density_levels``,
        ``dynamics_levels``; None for a last segment shorter than half a segment).
        """
        ids = np.array([t for t in tokens if t < self.info.size], dtype=np.int64)
        n, density, velocity = self.info.features(ids)
        result = {
            "notes": n,
            "density": round(density, 2),
            "density_level": self.spec.density_level(density) if n >= 2 else None,
            "dynamics": round(velocity, 1),
            "dynamics_level": self.spec.dynamics_level(velocity) if n >= 1 else None,
        }
        if self.spec.segmented and len(ids):
            f = segment_features(ids, self.info, self.spec.segment_s)
            enough = f["span"] >= self.spec.segment_s / 2
            result["density_levels"] = [self.spec.density_level(d) if ok and np.isfinite(d) else None
                                        for d, ok in zip(f["density"], enough)]
            result["dynamics_levels"] = [self.spec.dynamics_level(v) if ok and np.isfinite(v) else None
                                         for v, ok in zip(f["velocity"], enough)]
        return result

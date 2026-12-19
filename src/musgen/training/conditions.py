"""The condition interface: a dict of attributes <-> prefix token ids.

Every sequence starts with exactly one token per attribute, in a fixed order::

    COMPOSER_<x | ANY>  DENSITY_<bin | ANY>  DYNAMICS_<bin | ANY>  [BOS] music ...

``density`` is notes per second and ``dynamics`` the mean velocity, both measured on the
training window itself and split into quantile bins of the training data. Any attribute can be
``None`` (= ANY), because training randomly replaces attributes with ANY (condition dropout).
A later text front end only has to produce the same dict.
"""

from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass

import numpy as np

from ..data.maestro import OTHER, composer_slug

ATTRIBUTES = ("composer", "density", "dynamics")
LEVELS = {
    3: ["niedrig", "mittel", "hoch"],
    5: ["sehr niedrig", "niedrig", "mittel", "hoch", "sehr hoch"],
}
_LEVELS_EN = {
    3: ["low", "medium", "high"],
    5: ["very low", "low", "medium", "high", "very high"],
}


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


@dataclass
class ConditionSpec:
    composers: list[str]  # class labels in id order, OTHER included
    density_edges: list[float]  # n_bins - 1 boundaries in notes per second
    dynamics_edges: list[float]  # n_bins - 1 boundaries in mean velocity
    base_id: int  # first condition token id (= size of the MidiTok vocabulary)

    # ---- token layout -------------------------------------------------------------------
    @property
    def n_density(self) -> int:
        return len(self.density_edges) + 1

    @property
    def n_dynamics(self) -> int:
        return len(self.dynamics_edges) + 1

    def token_names(self) -> list[str]:
        names = [f"COMPOSER_{composer_slug(c)}" for c in self.composers] + ["COMPOSER_ANY"]
        names += [f"DENSITY_{i}" for i in range(self.n_density)] + ["DENSITY_ANY"]
        names += [f"DYNAMICS_{i}" for i in range(self.n_dynamics)] + ["DYNAMICS_ANY"]
        return names

    @property
    def n_tokens(self) -> int:
        return len(self.token_names())

    @property
    def prefix_len(self) -> int:
        return len(ATTRIBUTES)

    def _offsets(self):
        c = self.base_id
        d = c + len(self.composers) + 1
        y = d + self.n_density + 1
        return c, d, y

    def composer_token(self, index: int | None) -> int:
        c, _, _ = self._offsets()
        return c + (len(self.composers) if index is None else index)

    def density_token(self, level: int | None) -> int:
        _, d, _ = self._offsets()
        return d + (self.n_density if level is None else level)

    def dynamics_token(self, level: int | None) -> int:
        _, _, y = self._offsets()
        return y + (self.n_dynamics if level is None else level)

    def prefix_ids(self, composer: int | None = None, density: int | None = None,
                   dynamics: int | None = None) -> list[int]:
        return [self.composer_token(composer), self.density_token(density), self.dynamics_token(dynamics)]

    def any_prefix(self) -> list[int]:
        return self.prefix_ids()

    # ---- measuring and binning ----------------------------------------------------------
    def density_level(self, notes_per_s: float) -> int:
        return int(np.searchsorted(self.density_edges, notes_per_s, side="right"))

    def dynamics_level(self, mean_velocity: float) -> int:
        return int(np.searchsorted(self.dynamics_edges, mean_velocity, side="right"))

    # ---- user-facing --------------------------------------------------------------------
    def composer_index(self, name: str) -> int:
        """Accepts a class label, a slug or part of a name, e.g. 'chopin' or 'Frédéric Chopin'."""
        query = _ascii(name).strip()
        for i, label in enumerate(self.composers):
            if query in (_ascii(label), composer_slug(label).lower()):
                return i
        matches = [i for i, label in enumerate(self.composers) if query and query in _ascii(label)]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"unknown composer {name!r}; choose from {self.composers}")

    def _level(self, value, n_bins: int, attribute: str) -> int | None:
        if value is None:
            return None
        if isinstance(value, (int, np.integer)) and 0 <= value < n_bins:
            return int(value)
        text = str(value).strip().lower()
        for names in (LEVELS.get(n_bins, []), _LEVELS_EN.get(n_bins, [])):
            if text in names:
                return names.index(text)
        raise ValueError(f"{attribute}: use 0..{n_bins - 1} or one of {LEVELS.get(n_bins)}")

    def encode(self, condition: dict | None) -> list[int]:
        """{"composer": "Chopin", "density": "hoch", "dynamics": None} -> prefix token ids."""
        condition = condition or {}
        unknown = set(condition) - set(ATTRIBUTES)
        if unknown:
            raise ValueError(f"unknown attributes {sorted(unknown)}; supported: {ATTRIBUTES}")
        composer = condition.get("composer")
        return self.prefix_ids(
            composer=None if composer in (None, "ANY") else self.composer_index(composer),
            density=self._level(condition.get("density"), self.n_density, "density"),
            dynamics=self._level(condition.get("dynamics"), self.n_dynamics, "dynamics"),
        )

    def describe(self) -> str:
        """Human-readable meaning of every level (German)."""
        def ranges(edges, unit, fmt):
            bounds = [None, *edges, None]
            names = LEVELS.get(len(edges) + 1, [str(i) for i in range(len(edges) + 1)])
            out = []
            for i, name in enumerate(names):
                lo, hi = bounds[i], bounds[i + 1]
                span = f"< {fmt(hi)}" if lo is None else (f">= {fmt(lo)}" if hi is None else f"{fmt(lo)}-{fmt(hi)}")
                out.append(f"  {i} {name}: {span} {unit}")
            return out
        lines = ["composer: " + ", ".join(composer_slug(c) for c in self.composers) + " (oder None)"]
        lines += ["density (Noten pro Sekunde):", *ranges(self.density_edges, "Noten/s", lambda v: f"{v:.1f}")]
        lines += ["dynamics (mittlere Velocity):", *ranges(self.dynamics_edges, "", lambda v: f"{v:.0f}")]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ConditionSpec":
        return cls(**d)


def composer_list(classes: dict[str, str]) -> list[str]:
    """Distinct class labels from a composer -> class mapping, sorted, OTHER last."""
    labels = sorted({c for c in classes.values() if c != OTHER})
    return labels + [OTHER]

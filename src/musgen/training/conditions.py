"""The condition interface: a dict of attributes <-> condition token ids.

Two layouts. Window conditions (the first models)::

    COMPOSER_<x | ANY>  DENSITY_<bin | ANY>  DYNAMICS_<bin | ANY>  [BOS] music ...

Segment conditions (``segment_s`` set, optionally with a source token)::

    SOURCE_<x | ANY>  COMPOSER_<x | ANY>  [BOS]  DENSITY_a DYNAMICS_b  music of segment 0 ...
    ... TimeShift that reaches segment 1  DENSITY_c DYNAMICS_d  music of segment 1 ...

``density`` is notes per second and ``dynamics`` the mean velocity, measured on the window or
segment and split into quantile bins of the training data. In the segment layout the two control
tokens are inserted right after the TimeShift that crosses into a new segment of ``segment_s``
seconds; they describe that segment, so a list of levels gives a curve over the piece. ``source``
says where a performance comes from (MAESTRO's Disklavier or an audio transcription model).

Any attribute can be ``None`` (= ANY), because training randomly replaces attributes with ANY
(condition dropout). A later text front end only has to produce the same dict.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

import numpy as np

from ..data.maestro import OTHER, composer_slug

ATTRIBUTES = ("composer", "density", "dynamics", "source")
DEFAULT_SOURCE = "MAESTRO"  # generation imitates MAESTRO's real piano recordings unless asked otherwise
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


def source_slug(name: str) -> str:
    """Token name of a source, e.g. 'Transkun V2' -> 'TRANSKUN_V2'."""
    return re.sub(r"[^a-z0-9]+", "_", _ascii(str(name))).strip("_").upper()


@dataclass
class ConditionSpec:
    composers: list[str]  # class labels in id order, OTHER included
    density_edges: list[float]  # n_bins - 1 boundaries in notes per second
    dynamics_edges: list[float]  # n_bins - 1 boundaries in mean velocity
    base_id: int  # first condition token id (= size of the MidiTok vocabulary)
    sources: list[str] = field(default_factory=list)  # empty: no source token (window-layout models)
    segment_s: float | None = None  # set: density and dynamics are control tokens per segment

    # ---- token layout -------------------------------------------------------------------
    @property
    def n_density(self) -> int:
        return len(self.density_edges) + 1

    @property
    def n_dynamics(self) -> int:
        return len(self.dynamics_edges) + 1

    @property
    def segmented(self) -> bool:
        return self.segment_s is not None

    def token_names(self) -> list[str]:
        names = [f"COMPOSER_{composer_slug(c)}" for c in self.composers] + ["COMPOSER_ANY"]
        names += [f"DENSITY_{i}" for i in range(self.n_density)] + ["DENSITY_ANY"]
        names += [f"DYNAMICS_{i}" for i in range(self.n_dynamics)] + ["DYNAMICS_ANY"]
        if self.sources:
            names += [f"SOURCE_{source_slug(s)}" for s in self.sources] + ["SOURCE_ANY"]
        return names

    @property
    def n_tokens(self) -> int:
        return len(self.token_names())

    @property
    def prefix_attributes(self) -> tuple[str, ...]:
        """Attributes in the prefix, in order. In the segment layout density and dynamics are controls."""
        head = ("source",) if self.sources else ()
        return head + (("composer",) if self.segmented else ("composer", "density", "dynamics"))

    @property
    def prefix_len(self) -> int:
        return len(self.prefix_attributes)

    def _offsets(self):
        c = self.base_id
        d = c + len(self.composers) + 1
        y = d + self.n_density + 1
        s = y + self.n_dynamics + 1
        return c, d, y, s

    def composer_token(self, index: int | None) -> int:
        c, _, _, _ = self._offsets()
        return c + (len(self.composers) if index is None else index)

    def density_token(self, level: int | None) -> int:
        _, d, _, _ = self._offsets()
        return d + (self.n_density if level is None else level)

    def dynamics_token(self, level: int | None) -> int:
        _, _, y, _ = self._offsets()
        return y + (self.n_dynamics if level is None else level)

    def source_token(self, index: int | None) -> int:
        if not self.sources:
            raise ValueError("this model has no source token")
        _, _, _, s = self._offsets()
        return s + (len(self.sources) if index is None else index)

    def prefix_ids(self, composer: int | None = None, density: int | None = None,
                   dynamics: int | None = None, source: int | None = None) -> list[int]:
        ids = {"composer": self.composer_token(composer), "density": self.density_token(density),
               "dynamics": self.dynamics_token(dynamics)}
        if self.sources:
            ids["source"] = self.source_token(source)
        return [ids[a] for a in self.prefix_attributes]

    def control_ids(self, density: int | None = None, dynamics: int | None = None) -> list[int]:
        """The two control tokens of one segment (segment layout)."""
        return [self.density_token(density), self.dynamics_token(dynamics)]

    @property
    def default_source(self) -> int | None:
        return self.sources.index(DEFAULT_SOURCE) if DEFAULT_SOURCE in self.sources else None

    def any_prefix(self) -> list[int]:
        """Prefix without musical conditions (all ANY); a source token stays at the default, MAESTRO.

        This is the unconditional branch of classifier-free guidance: it removes composer, density
        and dynamics, not the recording style.
        """
        return self.prefix_ids(source=self.default_source)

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

    def source_index(self, name: str) -> int:
        """Accepts a source name or its slug, e.g. 'MAESTRO', 'aria-amt' or 'Transkun V2'."""
        for i, source in enumerate(self.sources):
            if source_slug(name) == source_slug(source):
                return i
        raise ValueError(f"unknown source {name!r}; choose from {self.sources}")

    def _level(self, value, n_bins: int, attribute: str) -> int | None:
        if value is None or (isinstance(value, str) and value.strip().upper() == "ANY"):
            return None
        if isinstance(value, (int, np.integer)) and 0 <= value < n_bins:
            return int(value)
        text = str(value).strip().lower()
        for names in (LEVELS.get(n_bins, []), _LEVELS_EN.get(n_bins, [])):
            if text in names:
                return names.index(text)
        raise ValueError(f"{attribute}: use 0..{n_bins - 1} or one of {LEVELS.get(n_bins)}")

    @staticmethod
    def _check(condition: dict | None) -> dict:
        condition = condition or {}
        unknown = set(condition) - set(ATTRIBUTES)
        if unknown:
            raise ValueError(f"unknown attributes {sorted(unknown)}; supported: {ATTRIBUTES}")
        return condition

    def encode(self, condition: dict | None) -> list[int]:
        """{"composer": "Chopin", "density": "hoch", "dynamics": None} -> prefix token ids.

        In the segment layout the prefix only holds source and composer; :meth:`controls` gives
        the tokens for density and dynamics. ``source`` defaults to MAESTRO (None or "ANY" = ANY)
        and is ignored by models without a source token.
        """
        condition = self._check(condition)
        composer = condition.get("composer")
        values = {"composer": None if composer in (None, "ANY") else self.composer_index(composer)}
        if not self.segmented:
            values["density"] = self._level(condition.get("density"), self.n_density, "density")
            values["dynamics"] = self._level(condition.get("dynamics"), self.n_dynamics, "dynamics")
        if self.sources:
            source = condition.get("source", DEFAULT_SOURCE)
            values["source"] = None if source in (None, "ANY") else self.source_index(source)
        return self.prefix_ids(**values)

    def controls(self, condition: dict | None, segment: int) -> list[int]:
        """Control tokens of ``segment`` (segment layout).

        A single level holds for the whole piece; a list gives one level per segment, and its last
        entry holds after its end. Missing attributes are ANY.
        """
        condition = self._check(condition)

        def pick(value):
            if isinstance(value, (list, tuple)):
                return value[min(segment, len(value) - 1)] if len(value) else None
            return value

        return self.control_ids(self._level(pick(condition.get("density")), self.n_density, "density"),
                                self._level(pick(condition.get("dynamics")), self.n_dynamics, "dynamics"))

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
        if self.sources:
            lines.append("source: " + ", ".join(self.sources) + f" (Standard beim Erzeugen: {DEFAULT_SOURCE})")
        where = f"pro Abschnitt von {self.segment_s:g} s" if self.segmented else "pro Trainingsfenster"
        lines += [f"density (Noten pro Sekunde, {where}):", *ranges(self.density_edges, "Noten/s", lambda v: f"{v:.1f}")]
        lines += [f"dynamics (mittlere Velocity, {where}):", *ranges(self.dynamics_edges, "", lambda v: f"{v:.0f}")]
        if self.segmented:
            lines.append("density und dynamics: ein Wert für das ganze Stück oder eine Liste, ein Wert pro Abschnitt")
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

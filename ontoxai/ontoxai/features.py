"""Common algorithm-feature schema shared by all rule programs.

A ``Fact`` is one (algorithm, feature, value) statement read from an ontology by a
named adapter mapping entry, with the RDF triples that support it. Facts are the
*knowledge* components of the diagnosis; mapping entries are the *adapter*
components.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .graphs import Triple

# feature -> allowed values. Multi-valued features may hold several values at once.
FEATURES: dict[str, tuple] = {
    "kind": ("exact", "approximate"),
    "search": ("population", "trajectory"),
    "adaptive_memory": (True, False),
    "memory_footprint": ("low", "medium", "high"),
    "multiobjective": (True,),
    "variables": ("continuous", "discrete"),
    "constraint_handling": ("penalty", "repair", "feasibility"),
    "convergence": ("fast", "medium", "slow"),
    "exploration": ("high", "low"),
    "adaptive_parameters": (True,),
    "hybrid": (True,),
}
MULTI_VALUED = {"search", "variables", "constraint_handling"}


@dataclass(frozen=True)
class Fact:
    alg: str
    feature: str
    value: object

    def key(self) -> str:
        return f"{self.alg}.{self.feature}={self.value}"


@dataclass
class Support:
    mapping: str                    # adapter mapping-entry id
    triples: tuple[Triple, ...]
    inferred: bool                  # uses a subClassOf chain or a property chain
    source_individual: str


@dataclass
class FeatureBase:
    """Facts for one ontology. ``support`` keeps provenance; ``synthetic`` marks
    facts added by a what-if/why-not edit or by fault injection (no triples)."""

    ontology: str
    candidates: list[str]
    support: dict[Fact, list[Support]] = field(default_factory=dict)
    synthetic: set[Fact] = field(default_factory=set)
    expressible: dict[str, bool] = field(default_factory=dict)
    aliases: dict[str, list[str]] = field(default_factory=dict)

    def facts(self) -> set[Fact]:
        return set(self.support) | self.synthetic

    def _index(self) -> dict:
        idx = self.__dict__.get("_idx")
        if idx is None:
            idx = {}
            for f in self.facts():
                idx.setdefault((f.alg, f.feature), set()).add(f.value)
            self.__dict__["_idx"] = idx
        return idx

    def values(self, alg: str, feature: str) -> set:
        return self._index().get((alg, feature), set())

    def has(self, alg: str, feature: str, value) -> bool:
        return value in self._index().get((alg, feature), ())

    def with_edits(self, add: frozenset[Fact] = frozenset(), remove: frozenset[Fact] = frozenset()) -> "FeatureBase":
        fb = FeatureBase(self.ontology, list(self.candidates),
                         {k: v for k, v in self.support.items() if k not in remove},
                         {f for f in self.synthetic if f not in remove} | set(add),
                         dict(self.expressible), dict(self.aliases))
        return fb

    def coverage(self) -> dict[str, float]:
        out = {}
        for feat in FEATURES:
            n = sum(1 for a in self.candidates if self.values(a, feat))
            out[feat] = n / len(self.candidates) if self.candidates else 0.0
        return out

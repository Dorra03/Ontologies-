"""Per-ontology adapters: map each ontology's own vocabulary to the common features.

Every mapping entry is declarative, has a stable id and is a diagnosable component.
No entry invents knowledge: an entry only reads a class, property or property chain
that the ontology itself asserts. Two entries involve a modelling choice and are
flagged as interpretive, so explanations can show it: "legacy catalogue", which
mirrors what the ontology's own recommender query assumes, and hybrid inheritance,
which gives a hybrid algorithm the features of its asserted components.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from rdflib import URIRef

from .features import FEATURES, Fact, FeatureBase, Support
from .graphs import OntologyGraph, frag, load, t
from .sources import load_json


@dataclass(frozen=True)
class Entry:
    id: str
    kind: str                 # type | prop | prop_literal | prop_threshold | chain | legacy | inherit
    feature: str
    value: object = None
    classes: tuple[str, ...] = ()
    prop: str = ""
    objects: tuple[str, ...] = ()
    literal_map: tuple[tuple[str, object], ...] = ()
    prop2: str = ""
    threshold: float = 0.0
    note: str = ""
    interpretive: bool = False


def _mh_entries(variant: str) -> list[Entry]:
    single = "single_Solution_based_search" if variant == "manual" else "single_solution_based_search"
    hybrid_classes = ("hybrid_Metaheuristic", "Hybridization_criterion") if variant == "manual" else ("hybrid_MH",)
    e = [
        Entry("mh.kind.exact", "type", "kind", "exact", classes=("ExactAlgorithm",)),
        Entry("mh.kind.approximate", "type", "kind", "approximate", classes=("ApproximateAlgorithm", "Metaheuristic", "MH")),
        Entry("mh.kind.legacy_catalogue", "legacy", "kind", "approximate",
              classes=("inspirationSource", "search_behavior") + hybrid_classes,
              note="Catalogue members typed only by inspiration, search-behaviour or hybrid classes are read as approximate, as in the first author's recommender queries.",
              interpretive=True),
        Entry("mh.search.population", "type", "search", "population", classes=("population_based_search",)),
        Entry("mh.search.trajectory", "type", "search", "trajectory", classes=(single,)),
        Entry("mh.memory.uses", "prop_literal", "adaptive_memory", prop="usesMemory",
              literal_map=(("true", True), ("false", False))),
        Entry("mh.mo.typed", "type", "multiobjective", True,
              classes=("multi_objective_handling", "pareto_based_hybrid", "decomposition_based_hybrid", "aggregation_based_hybrid")),
        Entry("mh.hybrid.typed", "type", "hybrid", True, classes=hybrid_classes),
        Entry("mh.hybrid.inherit", "inherit", "search", prop="hasHybridComponent",
              note="A hybrid inherits search behaviour and adaptive memory from its asserted components.",
              interpretive=True),
    ]
    if variant == "hybrid":
        e.append(Entry("mh.mo.hybridization_value", "prop", "multiobjective", True, prop="hasHybridizationType",
                       objects=("pareto_based_hybrid", "decomposition_based_hybrid", "aggregation_based_hybrid")))
    if variant == "manual":
        e += [
            Entry("mh.vars.continuous", "chain_type", "variables", "continuous", prop="handlesDecisionVariableType",
                  classes=("continuous_variables",)),
            Entry("mh.vars.discrete", "chain_type", "variables", "discrete", prop="handlesDecisionVariableType",
                  classes=("binary_variables", "integer_variables", "discrete_optimization")),
            Entry("mh.mo.supports", "chain_type", "multiobjective", True, prop="supportsObjectiveHandling",
                  classes=("multi_objective_handling",)),
        ]
    return e


def _a2_entries() -> list[Entry]:
    return [
        Entry("a2.kind.exact", "type", "kind", "exact", classes=("ExactAlgorithm",)),
        Entry("a2.kind.approximate", "type", "kind", "approximate", classes=("MetaheuristicAlgorithm",)),
        Entry("a2.search.population", "prop", "search", "population", prop="hasSearchBehavior", objects=("PopulationBased",)),
        Entry("a2.search.trajectory", "prop", "search", "trajectory", prop="hasSearchBehavior", objects=("TrajectoryBased",)),
        Entry("a2.memory.footprint", "prop_literal", "memory_footprint", prop="memoryRequirement",
              literal_map=(("low", "low"), ("medium", "medium"), ("high", "high"))),
        Entry("a2.memory.augmented", "type", "adaptive_memory", True, classes=("MemoryAugmented",)),
        Entry("a2.mo.typed", "type", "multiobjective", True, classes=("MultiObjective",)),
        Entry("a2.vars.continuous", "chain", "variables", "continuous", prop="suitableFor", prop2="hasProblemDomain",
              objects=("Continuous", "Mixed")),
        Entry("a2.vars.discrete", "chain", "variables", "discrete", prop="suitableFor", prop2="hasProblemDomain",
              objects=("Combinatorial", "Mixed")),
        Entry("a2.ch.penalty", "prop", "constraint_handling", "penalty", prop="supportsConstraintHandling", objects=("PenaltyMethod",)),
        Entry("a2.ch.repair", "prop", "constraint_handling", "repair", prop="supportsConstraintHandling", objects=("RepairOperator",)),
        Entry("a2.ch.feasibility", "prop", "constraint_handling", "feasibility", prop="supportsConstraintHandling", objects=("FeasibilityRule",)),
        Entry("a2.convergence", "prop_literal", "convergence", prop="convergenceSpeed",
              literal_map=(("fast", "fast"), ("medium", "medium"), ("slow", "slow"))),
        Entry("a2.exploration", "prop_threshold", "exploration", prop="explorationCapability", threshold=0.8,
              note="explorationCapability >= 0.8 is read as high, otherwise low."),
        Entry("a2.adaptive_params", "prop", "adaptive_parameters", True, prop="requiresParameterManipulation",
              objects=("AdaptiveParameterControl",)),
        Entry("a2.hybrid.typed", "type", "hybrid", True, classes=("HybridMetaheuristic",)),
    ]


def entries_for(key: str) -> list[Entry]:
    return _a2_entries() if key == "llm" else _mh_entries(key)


def expressible(key: str) -> dict[str, bool]:
    """Which common features the ontology's own vocabulary can state at all."""
    feats = {e.feature for e in entries_for(key) if e.kind != "inherit"}
    if any(e.kind == "inherit" for e in entries_for(key)):
        feats.add("adaptive_memory")
    return {f: f in feats for f in FEATURES}


@functools.lru_cache(maxsize=None)
def alias_table() -> dict[str, dict[str, str]]:
    """ontology key -> {IRI fragment -> canonical id}"""
    algs = load_json("algorithms.json")["algorithms"]
    mh = {a: x["id"] for x in algs for a in x["mh"]}
    a2 = {a: x["id"] for x in algs for a in x["a2"]}
    return {"manual": mh, "hybrid": mh, "llm": a2}


def canonical_ids() -> list[str]:
    return [x["id"] for x in load_json("algorithms.json")["algorithms"]]


def native_entries(key: str) -> list[Entry]:
    """Exactly the IRIs the first author's recommender query for this ontology tests.

    For the MH family the query is the Approach 1/3 query, whose class names predate
    MHv4's renaming; for the LLM ontology it is the Approach 2 query.
    """
    if key == "llm":
        keep = {"a2.kind.approximate", "a2.search.population", "a2.search.trajectory", "a2.memory.footprint"}
        return [e for e in _a2_entries() if e.id in keep]
    return [
        Entry("nat.kind.exact", "type", "kind", "exact", classes=("ExactAlgorithm",)),
        Entry("nat.kind.approximate", "type", "kind", "approximate",
              classes=("inspirationSource", "search_behavior", "hybrid_MH", "ApproximateAlgorithm")),
        Entry("nat.search.population", "type", "search", "population", classes=("population_based_search",)),
        Entry("nat.search.trajectory", "type", "search", "trajectory", classes=("single_solution_based_search",)),
        Entry("nat.memory.uses", "prop_literal", "adaptive_memory", prop="usesMemory",
              literal_map=(("true", True), ("false", False))),
    ]


def build_featurebase(key: str, graph: OntologyGraph | None = None,
                      disabled: frozenset[str] = frozenset(),
                      entries: list[Entry] | None = None) -> FeatureBase:
    og = graph or load(key)
    ns = og.ns
    aliases = alias_table()[key]
    present = og.individuals_by_fragment()
    by_canon: dict[str, list[URIRef]] = {}
    for fragment, ind in present.items():
        if fragment in aliases:
            by_canon.setdefault(aliases[fragment], []).append(ind)
    fb = FeatureBase(key, sorted(by_canon), expressible=expressible(key),
                     aliases={c: [frag(i) for i in inds] for c, inds in by_canon.items()})
    entries = [e for e in (entries if entries is not None else entries_for(key)) if e.id not in disabled]

    def add(alg, feature, value, entry, triples, inferred, ind):
        fact = Fact(alg, feature, value)
        fb.support.setdefault(fact, []).append(Support(entry.id, tuple(triples), inferred, frag(ind)))

    for canon, inds in by_canon.items():
        for ind in inds:
            types = og.types(ind)
            for e in entries:
                if e.kind in ("type", "legacy"):
                    for cname in e.classes:
                        ev = types.get(URIRef(str(ns) + cname))
                        if ev is not None:
                            add(canon, e.feature, e.value, e, ev.triples, ev.inferred, ind)
                            break
                elif e.kind == "prop":
                    for o in og.values(ind, URIRef(str(ns) + e.prop)):
                        if frag(o) in e.objects:
                            add(canon, e.feature, e.value, e, [t(ind, URIRef(str(ns) + e.prop), o)], False, ind)
                elif e.kind == "prop_literal":
                    lm = dict(e.literal_map)
                    for o in og.values(ind, URIRef(str(ns) + e.prop)):
                        v = str(o).strip().lower()
                        if v in lm:
                            add(canon, e.feature, lm[v], e, [t(ind, URIRef(str(ns) + e.prop), o)], False, ind)
                elif e.kind == "prop_threshold":
                    for o in og.values(ind, URIRef(str(ns) + e.prop)):
                        try:
                            v = float(str(o))
                        except ValueError:
                            continue
                        add(canon, e.feature, "high" if v >= e.threshold else "low", e,
                            [t(ind, URIRef(str(ns) + e.prop), o)], False, ind)
                elif e.kind == "chain":
                    p1, p2 = URIRef(str(ns) + e.prop), URIRef(str(ns) + e.prop2)
                    for mid in og.values(ind, p1):
                        for o in og.values(mid, p2):
                            if frag(o) in e.objects:
                                add(canon, e.feature, e.value, e, [t(ind, p1, mid), t(mid, p2, o)], True, ind)
                elif e.kind == "chain_type":
                    p1 = URIRef(str(ns) + e.prop)
                    for mid in og.values(ind, p1):
                        mtypes = og.types(mid) if isinstance(mid, URIRef) else {}
                        for cname in e.classes:
                            ev = mtypes.get(URIRef(str(ns) + cname))
                            if ev is not None:
                                add(canon, e.feature, e.value, e, [t(ind, p1, mid)] + list(ev.triples), True, ind)
                                break
    # hybrid inheritance from asserted components (after base facts exist)
    inherit = [e for e in entries if e.kind == "inherit"]
    if inherit:
        e = inherit[0]
        prop = URIRef(str(ns) + e.prop)
        for canon, inds in by_canon.items():
            for ind in inds:
                for comp in og.values(ind, prop):
                    comp_canon = aliases.get(frag(comp))
                    if not comp_canon:
                        continue
                    base = t(ind, prop, comp)
                    for feat in ("search", "adaptive_memory"):
                        for fact, sups in list(fb.support.items()):
                            if fact.alg == comp_canon and fact.feature == feat and not any(s.mapping == e.id for s in sups):
                                tri = (base,) + sups[0].triples
                                add(canon, feat, fact.value, e, tri, True, ind)
    return fb


def mapping_table() -> list[dict]:
    rows = []
    for key in ("manual", "llm", "hybrid"):
        for e in entries_for(key):
            rows.append({"ontology": key, "id": e.id, "reads": e.kind, "classes": list(e.classes),
                         "property": e.prop, "objects": list(e.objects), "feature": e.feature,
                         "value": e.value, "interpretive": e.interpretive, "note": e.note})
    return rows

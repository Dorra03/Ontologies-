"""Benchmark problems and the input layer (profile -> what each recommender reads).

Input-mapping entries are diagnosable components of the *input* layer.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from rdflib import BNode, Literal, URIRef
from rdflib.namespace import RDF

from .graphs import A2, MH, OntologyGraph
from .sources import load_json


@dataclass(frozen=True)
class Problem:
    id: str
    family: str
    level: str
    canonical: bool
    name: str
    profile: tuple[tuple[str, object], ...]
    description: str
    paraphrase: str

    def p(self, dim: str):
        return dict(self.profile)[dim]

    def with_profile(self, **changes) -> "Problem":
        prof = dict(self.profile)
        prof.update(changes)
        return Problem(self.id, self.family, self.level, self.canonical, self.name,
                       tuple(sorted(prof.items())), self.description, self.paraphrase)


@functools.lru_cache(maxsize=None)
def benchmark() -> tuple[Problem, ...]:
    data = load_json("benchmark.json")
    return tuple(Problem(x["id"], x["family"], x["level"], x["canonical"], x["name"],
                         tuple(sorted(x["profile"].items())), x["description"], x["paraphrase"])
                 for x in data["problems"])


def by_id() -> dict[str, Problem]:
    return {p.id: p for p in benchmark()}


def dimensions() -> dict[str, list]:
    return load_json("benchmark.json")["dimensions"]


# ---- input layer -----------------------------------------------------------
# Each entry derives one boolean/enum the rule programs read. ``alternatives``
# lists the plausible readings, used by diagnosis when the input layer is blamed.

INPUT_MAP = {
    "time_pressed": {"id": "in.time_pressed", "doc": "time_budget == tight or real_time",
                     "fn": lambda pr: pr["time_budget"] == "tight" or bool(pr["real_time"])},
    "hard": {"id": "in.hard", "doc": "constraints == hard",
             "fn": lambda pr: pr["constraints"] == "hard"},
    "exact_required": {"id": "in.exact_required", "doc": "solution == exact",
                       "fn": lambda pr: pr["solution"] == "exact"},
    "rugged": {"id": "in.rugged", "doc": "landscape in {multimodal, rugged, deceptive}",
               "fn": lambda pr: pr["landscape"] in ("multimodal", "rugged", "deceptive")},
    "continuous": {"id": "in.continuous", "doc": "variables in {continuous, mixed}",
                   "fn": lambda pr: pr["variables"] in ("continuous", "mixed")},
    "discrete": {"id": "in.discrete", "doc": "variables in {permutation, binary, integer, mixed}",
                 "fn": lambda pr: pr["variables"] in ("permutation", "binary", "integer", "mixed")},
}


def derive_inputs(problem: Problem, overrides: dict | None = None) -> dict:
    prof = dict(problem.profile)
    out = dict(prof)
    for name, entry in INPUT_MAP.items():
        out[name] = entry["fn"](prof)
    if overrides:
        out.update(overrides)
    return out


# ---- injection into each ontology vocabulary ---------------------------------

def problem_iri(ns, pid: str) -> URIRef:
    return URIRef(f"{ns}OXP_{pid}")


def inject(og: OntologyGraph, problems, vocab: str = "query") -> OntologyGraph:
    """Add problem individuals to a copy of the graph.

    vocab='query': use exactly the IRIs the first author's recommender query tests
    (most generous reading). vocab='own': use the ontology's own class names, which
    differ from the query for MHv4 after its OntoClean renaming.
    """
    g2 = og.copy()
    g = g2.g
    for pr in problems:
        inp = derive_inputs(pr)
        if og.key == "llm":
            s = problem_iri(A2, pr.id)
            g.add((s, RDF.type, A2.ProblemCharacteristic))
            g.add((s, A2.hasRealTimeRequirement, A2.YesRealTime if inp["time_pressed"] else A2.NoRealTime))
            g.add((s, A2.hasConstraintType, A2.HardConstraint if inp["hard"] else A2.SoftConstraint))
            continue
        s = problem_iri(MH, pr.id)
        own = vocab == "own" and og.key == "manual"
        g.add((s, RDF.type, MH.Problem if own else MH.problem))
        g.add((s, MH.hasSolutionRequirement, Literal("exact" if inp["exact_required"] else "approximate")))
        if inp["time_pressed"]:
            c = BNode()
            g.add((s, MH.hasConstraint, c))
            g.add((c, MH.hasResourceType, MH.time_Constraint))
        if inp["hard"]:
            c = BNode()
            g.add((s, MH.hasConstraint, c))
            g.add((c, MH.hasConstraintStrictness, MH.hard_Constraint if own else MH.hard_constraints))
    return g2

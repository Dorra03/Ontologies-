"""Recommendation pipeline: a rule set (native | shared) applied to one ontology.

``native`` is the ontology's own SPARQL scoring, reproduced exactly; ``shared`` is the
common rule set applied identically to every ontology."""

from __future__ import annotations

import functools

from .adapters import build_featurebase
from .native import native_featurebase, program as native_program
from .problems import benchmark, derive_inputs
from .rules import evaluate
from .shared_rules import PROGRAM as SHARED
from .sources import CONDITIONS

RULESETS = ("native", "shared")


@functools.lru_cache(maxsize=None)
def featurebase(key: str):
    return build_featurebase(key)


def pipeline(ruleset: str, key: str):
    """(program, featurebase) for one cell of the design."""
    if ruleset == "native":
        return native_program(key), native_featurebase(key)
    return SHARED, featurebase(key)


def recommend(ruleset: str, key: str, problem, fb=None, program=None, input_overrides=None):
    prog, base = pipeline(ruleset, key)
    return evaluate(program or prog, fb or base, derive_inputs(problem, input_overrides), problem.id)


def run_all(problems=None):
    problems = problems or benchmark()
    return {(rs, k): {p.id: recommend(rs, k, p) for p in problems} for rs in RULESETS for k in CONDITIONS}

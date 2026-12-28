"""The first author's recommenders: run unchanged, and as verified rule programs.

``run_sparql`` executes her ``recommender_ranked_preview.sparql`` byte-for-byte on
a copy of the ontology with benchmark problems injected. ``program`` is the same
logic as a ``rules.Program``; ``verify`` checks that both give identical scores for
every (problem, candidate), so diagnosis and explanation can use the fast program.
"""

from __future__ import annotations

import functools


from .adapters import alias_table, build_featurebase, native_entries
from .graphs import A2, MH, frag, load
from .problems import benchmark, derive_inputs, inject, problem_iri
from .rules import Program, Rule, evaluate
from .sources import ONTOLOGIES, read_query

SRC_MH = "sparql_approach{1_first,3_hybrid}/recommender_ranked_preview.sparql"
SRC_A2 = "sparql_approach2_llm/recommender_ranked_preview.sparql"


def program(key: str) -> Program:
    if key == "llm":
        return Program("native.llm", (
            Rule("nat2.gate", "gate", "kind", ("approximate",), source=SRC_A2,
                 text="candidates are subclasses of mh:MetaheuristicAlgorithm"),
            Rule("nat2.base", "score", None, (), 1.0, source=SRC_A2, text="base score 1"),
            Rule("nat2.traj", "score", "search", ("trajectory",), 1.0, (("time_pressed", (True,)),), SRC_A2,
                 "real-time requirement -> +1 TrajectoryBased"),
            Rule("nat2.pop", "score", "search", ("population",), 1.0, (("time_pressed", (False,)),), SRC_A2,
                 "no real-time requirement -> +1 PopulationBased"),
            Rule("nat2.mem_hard", "score", "memory_footprint", ("medium", "high"), 1.0, (("hard", (True,)),), SRC_A2,
                 "hard constraint -> +1 memoryRequirement medium/high"),
            Rule("nat2.mem_soft", "score", "memory_footprint", ("low",), 1.0, (("hard", (False,)),), SRC_A2,
                 "no hard constraint -> +1 memoryRequirement low"),
        ), "Approach 2 ranked recommender, transliterated")
    return Program(f"native.{key}", (
        Rule("nat1.gate_approx", "gate", "kind", ("approximate",), when=(("exact_required", (False,)),), source=SRC_MH,
             text="approximate requirement -> catalogue or ApproximateAlgorithm members"),
        Rule("nat1.gate_exact", "gate", "kind", ("exact",), when=(("exact_required", (True,)),), source=SRC_MH,
             text="exact requirement -> ExactAlgorithm members"),
        Rule("nat1.base", "score", None, (), 1.0, source=SRC_MH, text="base score 1"),
        Rule("nat1.traj", "score", "search", ("trajectory",), 1.0, (("time_pressed", (True,)),), SRC_MH,
             "time constraint -> +1 single_solution_based_search"),
        Rule("nat1.pop", "score", "search", ("population",), 1.0, (("time_pressed", (False,)),), SRC_MH,
             "no time constraint -> +1 population_based_search"),
        Rule("nat1.mem_true", "score", "adaptive_memory", (True,), 1.0, (("hard", (True,)),), SRC_MH,
             "hard constraint -> +1 usesMemory true"),
        Rule("nat1.mem_false", "score", "adaptive_memory", (False,), 1.0, (("hard", (False,)),), SRC_MH,
             "no hard constraint -> +1 usesMemory false"),
    ), "Approach 1/3 ranked recommender, transliterated")


@functools.lru_cache(maxsize=None)
def native_featurebase(key: str):
    return build_featurebase(key, entries=native_entries(key))


def run_program(key: str, problems=None) -> dict:
    fb = native_featurebase(key)
    prog = program(key)
    return {p.id: evaluate(prog, fb, derive_inputs(p), p.id) for p in (problems or benchmark())}


def run_sparql(key: str, problems=None, vocab: str = "query") -> dict[str, dict[str, float]]:
    """{problem id: {candidate fragment or canonical id: max score}} from her query."""
    problems = list(problems or benchmark())
    og = inject(load(key), problems, vocab=vocab)
    q = read_query(ONTOLOGIES[key])
    ns = A2 if key == "llm" else MH
    wanted = {str(problem_iri(ns, p.id)): p.id for p in problems}
    aliases = alias_table()[key]
    out: dict[str, dict[str, float]] = {p.id: {} for p in problems}
    for row in og.g.query(q):
        pid = wanted.get(str(row.problem))
        if pid is None:
            continue
        name = aliases.get(frag(row.algorithm), "?" + frag(row.algorithm))
        sc = float(row.score)
        out[pid][name] = max(sc, out[pid].get(name, float("-inf")))
    return out


def verify(key: str) -> dict:
    sparql = run_sparql(key)
    prog = run_program(key)
    mismatches, unknown = [], set()
    for pid, rows in sparql.items():
        mine = prog[pid].scores()
        for a, v in rows.items():
            if a.startswith("?"):
                unknown.add(a[1:])
                continue
            if abs(mine.get(a, float("nan")) - v) > 1e-9:
                mismatches.append((pid, a, v, mine.get(a)))
        for a in mine:
            if a not in rows:
                mismatches.append((pid, a, None, mine[a]))
    return {"ontology": key, "problems": len(sparql), "rows": sum(len(r) for r in sparql.values()),
            "mismatches": mismatches[:20], "n_mismatches": len(mismatches),
            "unknown_individuals": sorted(unknown)}

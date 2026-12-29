"""Reference labels and tie-robust ranking metrics.

Recommenders with integer scores produce many ties; any fixed tie order would be
arbitrary. Every metric here is its *expectation over a uniformly random order of
tied candidates*, computed exactly (by linearity) from the score groups.
"""

from __future__ import annotations

import functools
import math

from .adapters import canonical_ids
from .rules import Outcome
from .sources import load_json

GAIN = {"R": 2, "A": 1, "W": 0, "X": 0}


@functools.lru_cache(maxsize=None)
def _labels():
    return load_json("reference_labels.json"), {a["id"]: a["group"] for a in load_json("algorithms.json")["algorithms"]}


def label(problem, alg: str) -> str:
    data, groups = _labels()
    fam = data["families"][problem.family]
    pr = data["problems"].get(problem.id, {})
    g = groups[alg]
    if alg in pr.get("algorithms", {}):
        return pr["algorithms"][alg]
    if g in pr.get("groups", {}):
        return pr["groups"][g]
    if alg in fam.get("algorithms", {}):
        return fam["algorithms"][alg]
    if g in fam.get("groups", {}):
        return fam["groups"][g]
    return data["default"]


def labels_for(problem) -> dict[str, str]:
    return {a: label(problem, a) for a in canonical_ids()}


def _disc(pos: int) -> float:
    return 1.0 / math.log2(pos + 1)


def position_probs(outcome: Outcome, k: int) -> dict[str, list[float]]:
    """alg -> expected discount mass and P(in top-k), via uniform positions within tie groups."""
    out = {}
    for s in outcome.ranking:
        best, worst = outcome.rank_bounds(s.alg)
        n = worst - best + 1
        p_in = sum(1 for pos in range(best, worst + 1) if pos <= k) / n
        disc = sum(_disc(pos) for pos in range(best, worst + 1) if pos <= k) / n
        out[s.alg] = [p_in, disc]
    return out


def ideal_dcg(gains: list[int], k: int) -> float:
    g = sorted(gains, reverse=True)[:k]
    return sum(x * _disc(i + 1) for i, x in enumerate(g))


def evaluate_outcome(problem, outcome: Outcome, k: int, catalog: list[str]) -> dict:
    lab = labels_for(problem)
    pp = position_probs(outcome, k)
    exp_rel = sum(p for a, (p, _) in pp.items() if lab[a] in ("R", "A"))
    exp_R = sum(p for a, (p, _) in pp.items() if lab[a] == "R")
    exp_X = sum(p for a, (p, _) in pp.items() if lab[a] == "X")
    dcg = sum(GAIN[lab[a]] * d for a, (_, d) in pp.items())
    n_ret = min(k, len(outcome.ranking))
    idcg_global = ideal_dcg([GAIN[v] for v in lab.values()], k)
    idcg_cat = ideal_dcg([GAIN[lab[a]] for a in catalog], k)
    n_R_global = sum(1 for v in lab.values() if v == "R")
    n_R_cat = sum(1 for a in catalog if lab[a] == "R")
    tied_at_k = 0.0
    if outcome.ranking and len(outcome.ranking) > k:
        b = outcome.rank_bounds(outcome.ranking[k - 1].alg)
        tied_at_k = float(b[0] <= k < b[1])
    return {
        "P": exp_rel / k,                     # acceptable-or-better precision (missing slots count as misses)
        "P_R": exp_R / k,
        "R": exp_R / n_R_global if n_R_global else None,
        "R_cat": exp_R / n_R_cat if n_R_cat else None,
        "nDCG": dcg / idcg_global if idcg_global else None,
        "nDCG_cat": dcg / idcg_cat if idcg_cat else None,
        "harm": exp_X / k,
        "any_harm": 1.0 - math.prod(1 - p for a, (p, _) in pp.items() if lab[a] == "X"),
        "hit": 1.0 - math.prod(1 - p for a, (p, _) in pp.items() if lab[a] in ("R", "A")),
        "returned": n_ret,
        "abstain": float(len(outcome.ranking) == 0),
        "tie_at_k": tied_at_k,
        "catalog_has_R": float(n_R_cat > 0),
    }

"""Final recommendation: one metaheuristic to use, with confidence and reasons.

Each ontology keeps its own ranking; this step only reads their explained top-k lists. The combination rule is fixed in advance and has no
learned parameters, so it cannot overfit the benchmark:

  support_o(a) = P(a in top-k of ontology o), exact over tie orders
  S(a)         = sum_o w_o * support_o(a)            (default: w_o = 1 for every o)
  tie-break    = mean normalised score of a across the ontologies that list it

A list that is mostly one large tie spreads its support thinly over many
candidates, so an undecided ontology automatically contributes little.

Confidence of an item:
  high    guaranteed in the top-k of at least two ontologies
  medium  guaranteed in one ontology, or possible in at least two
  low     possible in only one ontology
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .explain import contrast, why, why_not
from .metrics import position_probs
from .problems import Problem, dimensions
from .recommend import featurebase, recommend
from .rules import Outcome, Scored
from .sources import CONDITIONS, load_json

LABELS = {a["id"]: a["label"] for a in load_json("algorithms.json")["algorithms"]}


@dataclass
class Item:
    alg: str
    label: str
    S: float
    confidence: str
    support: dict          # ontology -> P(in top-k)
    guaranteed_in: list
    tiebreak: float


@dataclass
class Final:
    problem: Problem
    k: int
    items: list            # ranked Items (all candidates with any support)
    per_ontology: dict     # ontology -> {"top": [...], "decisive": int, "tie_at_boundary": int}
    weights: dict = field(default_factory=dict)

    @property
    def pick(self) -> Item | None:
        return self.items[0] if self.items else None

    def outcome(self) -> Outcome:
        """The combined ranking as an Outcome, so the same tie-aware metrics apply."""
        return Outcome(self.problem.id, [Scored(i.alg, round(i.S, 6), []) for i in self.items], {}, [])


def _confidence(guaranteed: int, possible: int) -> str:
    if guaranteed >= 2:
        return "high"
    if guaranteed == 1 or possible >= 2:
        return "medium"
    return "low"


def combine(problem: Problem, k: int = 5, weights: dict | None = None, ruleset: str = "shared",
            input_overrides: dict | None = None) -> Final:
    weights = weights or {o: 1.0 for o in CONDITIONS}
    outs = {o: recommend(ruleset, o, problem, input_overrides=input_overrides) for o in CONDITIONS}
    support, norm, guar, per = {}, {}, {}, {}
    for o, out in outs.items():
        pp = position_probs(out, k)
        sc = out.scores()
        lo, hi = (min(sc.values()), max(sc.values())) if sc else (0.0, 0.0)
        g = set(out.guaranteed_topk(k))
        top = [s.alg for s in out.ranking[:k]]
        boundary = 0
        if len(out.ranking) > k:
            b = out.rank_bounds(out.ranking[k - 1].alg)
            boundary = b[1] - b[0] + 1 if b[0] <= k < b[1] else 0
        per[o] = {"top": top, "decisive": len(g), "tie_at_boundary": boundary,
                  "scores": {s.alg: s.score for s in out.ranking[:k]}}
        for a, (p, _) in pp.items():
            if p > 0:
                support.setdefault(a, {})[o] = p
            norm.setdefault(a, []).append((sc[a] - lo) / (hi - lo) if hi > lo else 0.0)
            if a in g:
                guar.setdefault(a, []).append(o)
    items = []
    for a, sup in support.items():
        S = sum(weights[o] * p for o, p in sup.items())
        gl = guar.get(a, [])
        items.append(Item(a, LABELS[a], round(S, 6), _confidence(len(gl), len(sup)), dict(sup), gl,
                          sum(norm[a]) / len(norm[a])))
    items.sort(key=lambda i: (-i.S, -i.tiebreak, i.alg))
    # fold the tie-break into S so downstream metrics see a strict order where it exists
    for idx, it in enumerate(items):
        it.S = round(it.S + 1e-3 * it.tiebreak, 6)
    return Final(problem, k, items, per, weights)


# ------------------------------------------------------------- explanation

def explain_pick(final: Final, alg: str | None = None, ruleset: str = "shared") -> dict:
    """Per-ontology reasons for an item of the final list: a why where the ontology
    supports it, the minimal knowledge edit where it does not, and a contrast with
    the runner-up in the ontology that supports the item most."""
    item = next((i for i in final.items if i.alg == (alg or final.pick.alg)), None)
    if item is None:
        return {"error": f"{alg} has no support"}
    p, k = final.problem, final.k
    per = {}
    for o in CONDITIONS:
        if o in item.support:
            per[o] = {"supports": True, "p_in_topk": item.support[o], "why": why(ruleset, o, p, item.alg, k)}
        elif item.alg not in featurebase(o).candidates:
            per[o] = {"supports": False, "reason": "not in this ontology's catalogue"}
        else:
            wn = why_not(ruleset, o, p, item.alg, k, max_solutions=1)
            per[o] = {"supports": False, "why_not": wn}
    best_o = max(item.support, key=item.support.get)
    rival = next((i.alg for i in final.items if i.alg != item.alg and best_o in i.support), None)
    vs = contrast(ruleset, best_o, p, item.alg, rival) if rival else None
    return {"alg": item.alg, "label": item.label, "confidence": item.confidence, "S": item.S,
            "per_ontology": per, "contrast": vs}


def alternatives_if(final: Final, ruleset: str = "shared") -> list[dict]:
    """How the pick changes if the user's situation changes (what-if on the inputs)."""
    p = final.problem
    flips = []
    if p.p("time_budget") != "tight":
        flips.append(("time_budget", "tight", "if you had very little time"))
    else:
        flips.append(("time_budget", "generous", "if you had plenty of time"))
    if p.p("eval_cost") == "cheap":
        flips.append(("eval_cost", "expensive", "if each evaluation were expensive"))
    if p.p("solution") == "approximate":
        flips.append(("solution", "exact", "if you needed a proven optimum"))
    if p.p("objective") == "single":
        flips.append(("objective", "multi", "if you had several conflicting objectives"))
    out = []
    for dim, val, text in flips:
        f2 = combine(p.with_profile(**{dim: val}), final.k, final.weights, ruleset)
        if f2.pick and f2.pick.alg != (final.pick.alg if final.pick else None):
            out.append({"condition": text, "dim": dim, "value": val, "pick": f2.pick.alg, "label": f2.pick.label})
    return out


# ---------------------------------------------------------------- input

def problem_from_profile(profile: dict, text: str = "", pid: str = "USER") -> Problem:
    dims = dimensions()
    full = {}
    for d, vals in dims.items():
        v = profile.get(d)
        if isinstance(v, str) and v.lower() in ("true", "false") and True in vals:
            v = v.lower() == "true"
        if v not in vals:
            raise ValueError(f"{d} must be one of {vals}, got {v!r}")
        full[d] = v
    return Problem(pid, "USER", "-", False, "user problem", tuple(sorted(full.items())), text, text)


def parse_text(text: str) -> dict:
    """LLM parser (local Ollama) -> profile. Raises if the model is unreachable."""
    import json

    from .llm import chat, parse_prompt, parse_schema
    rec = chat(parse_prompt(text), parse_schema(), num_predict=300)
    d = json.loads(rec["content"])
    dims = dimensions()
    prof, unsure = {}, []
    for dim, vals in dims.items():
        v = d.get(dim)
        if isinstance(v, str) and v.lower() in ("true", "false") and True in vals:
            v = v.lower() == "true"
        if v in vals:
            prof[dim] = v
        else:
            prof[dim] = vals[0] if dim != "landscape" else "unknown"
            unsure.append(dim)
    return {"profile": prof, "unparsed": unsure}

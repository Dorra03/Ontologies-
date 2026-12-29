"""why / why-not / what-if explanations, each checked by re-running the pipeline.

An explanation is a set of *edits* to one layer of the pipeline:
  knowledge  add or remove a Fact in the ontology's feature base
  adapter    disable one adapter mapping entry
  rule       delete a rule, or rescale its weight
  input      change one problem dimension (what-if) or one derived input
Every reported why-not / what-if edit set is applied and the pipeline re-run (the
oracle); only edit sets that actually produce the claimed outcome are returned.
"""

from __future__ import annotations

import functools
import itertools
import time
from dataclasses import dataclass

from .adapters import build_featurebase, entries_for, native_entries
from .features import Fact, FeatureBase
from .problems import Problem, derive_inputs, dimensions
from .recommend import pipeline
from .rules import Outcome, Program, Rule, evaluate

LAYERS = ("knowledge", "adapter", "rule", "input")
EXCLUSIVE = {"kind", "adaptive_memory", "memory_footprint", "convergence", "exploration", "search"}


def plausible_add(fb: FeatureBase, alg: str, feature: str, value) -> bool:
    """A knowledge addition only fills a gap: it must not contradict a value the
    ontology already gives (search may hold both values only for hybrids)."""
    have = fb.values(alg, feature)
    if not have or value in have or feature not in EXCLUSIVE:
        return True
    return feature == "search" and bool(fb.values(alg, "hybrid"))


@dataclass(frozen=True)
class Edit:
    layer: str
    op: str            # add_fact | remove_fact | disable_entry | delete_rule | scale_rule | set_dim | set_input
    target: str
    value: object = None

    def describe(self) -> str:
        return f"{self.layer}:{self.op}({self.target}{'' if self.value is None else '=' + str(self.value)})"


@functools.lru_cache(maxsize=4096)
def _fb_disabled(ruleset: str, key: str, disabled: frozenset) -> FeatureBase:
    ents = native_entries(key) if ruleset == "native" else entries_for(key)
    return build_featurebase(key, entries=ents, disabled=disabled)


def _parse_fact(target: str, value) -> Fact:
    alg, feat = target.split(".", 1)
    return Fact(alg, feat, value)


def apply(ruleset: str, key: str, problem: Problem, edits, base_prog: Program | None = None,
          base_fb: FeatureBase | None = None) -> tuple[Program, FeatureBase, Problem, dict]:
    prog, fb = pipeline(ruleset, key)
    prog = base_prog or prog
    disabled = frozenset(e.target for e in edits if e.op == "disable_entry")
    if disabled:
        fb = _fb_disabled(ruleset, key, disabled)
    elif base_fb is not None:
        fb = base_fb
    add = frozenset(_parse_fact(e.target, e.value) for e in edits if e.op == "add_fact")
    rem = frozenset(_parse_fact(e.target, e.value) for e in edits if e.op == "remove_fact")
    if add or rem:
        fb = fb.with_edits(add, rem)
    for e in edits:
        if e.op == "delete_rule":
            prog = prog.without(e.target)
        elif e.op == "scale_rule":
            r = prog.rule(e.target)
            prog = prog.replaced(Rule(r.id, r.kind, r.feature, r.values, r.weight * e.value, r.when, r.source, r.text))
    pr = problem
    dims = {e.target: e.value for e in edits if e.op == "set_dim"}
    if dims:
        pr = problem.with_profile(**dims)
    overrides = {e.target: e.value for e in edits if e.op == "set_input"} or None
    return prog, fb, pr, overrides


def run(ruleset, key, problem, edits=(), base_prog=None, base_fb=None) -> Outcome:
    prog, fb, pr, ov = apply(ruleset, key, problem, edits, base_prog, base_fb)
    return evaluate(prog, fb, derive_inputs(pr, ov), problem.id)


# ---------------------------------------------------------------------------- why

def why(ruleset, key, problem, alg, k=5, base_prog=None, base_fb=None) -> dict:
    prog, fb = pipeline(ruleset, key)
    prog, fb = base_prog or prog, base_fb or fb
    out = evaluate(prog, fb, derive_inputs(problem), problem.id)
    sc = {s.alg: s for s in out.ranking}
    if alg not in sc:
        return {"alg": alg, "status": "excluded" if alg in out.excluded else "absent",
                "failed_gates": out.excluded.get(alg, [])}
    me = sc[alg]
    others = sorted((s.score for s in out.ranking if s.alg != alg), reverse=True)
    ck = others[k - 1] if len(others) >= k else float("-inf")
    guaranteed = me.score > ck + 1e-9
    fixed = sum(c.weight for c in me.contributions if c.fact is None or c.weight < 0)
    pos = sorted((c for c in me.contributions if c.fact is not None and c.weight > 0), key=lambda c: -c.weight)
    need_strict = guaranteed
    chosen, total = [], fixed
    for c in pos:
        if (total > ck + 1e-9) if need_strict else (total >= ck - 1e-9):
            break
        chosen.append(c)
        total += c.weight
    supports = []
    for c in me.contributions:
        if c.fact is None:
            continue
        sup = fb.support.get(c.fact, [])
        supports.append({
            "rule": c.rule, "weight": c.weight, "fact": c.fact.key(),
            "decisive": c in chosen,
            "synthetic": c.fact in fb.synthetic,
            "mapping": sorted({s.mapping for s in sup}),
            "inferred": bool(sup) and all(s.inferred for s in sup),
            "triples": [list(tr) for tr in (sup[0].triples if sup else ())],
        })
    gates = []
    for rid in out.active_rules:
        r = prog.rule(rid)
        if r.kind == "gate":
            hit = sorted(fb.values(alg, r.feature) & set(r.values), key=str)
            gates.append({"rule": rid, "fact": Fact(alg, r.feature, hit[0]).key() if hit else None})
    return {"alg": alg, "status": "guaranteed" if guaranteed else ("possible" if out.p_in_topk(alg, k) > 0 else "outside"),
            "score": me.score, "kth_competitor_score": ck, "rank_bounds": out.rank_bounds(alg),
            "decisive_size": len(chosen), "n_contributions": len(supports), "contributions": supports,
            "gates": gates}


def contrast(ruleset, key, problem, a, b) -> dict:
    """Why a rather than b: rules that separate them."""
    out = run(ruleset, key, problem)
    sc = {s.alg: s for s in out.ranking}
    if a not in sc or b not in sc:
        return {"a": a, "b": b, "note": "one of them is excluded", "excluded": {x: out.excluded.get(x) for x in (a, b)}}
    ra = {c.rule: c.weight for c in sc[a].contributions}
    rb = {c.rule: c.weight for c in sc[b].contributions}
    diff = [{"rule": r, "a": ra.get(r, 0.0), "b": rb.get(r, 0.0)} for r in sorted(set(ra) | set(rb)) if ra.get(r, 0) != rb.get(r, 0)]
    return {"a": a, "b": b, "score_a": sc[a].score, "score_b": sc[b].score, "separating_rules": diff}


# ------------------------------------------------------------------------ why-not

def _target_met(out: Outcome, alg: str, k: int, goal: str) -> bool:
    if goal == "in":
        b = out.rank_bounds(alg)
        return b is not None and b[1] <= k
    b = out.rank_bounds(alg)
    return b is None or b[0] > k          # goal "out": cannot appear in top-k under any tie order


def edit_pool(ruleset, key, problem, alg, k, goal, layers=LAYERS, base_prog=None, base_fb=None) -> dict[str, list[Edit]]:
    prog, fb = pipeline(ruleset, key)
    prog, fb = base_prog or prog, base_fb or fb
    inputs = derive_inputs(problem)
    out = evaluate(prog, fb, inputs, problem.id)
    active = [prog.rule(r) for r in out.active_rules]
    pool = {l: [] for l in layers}
    scores = out.scores()
    s_alg = scores.get(alg)
    if "knowledge" in layers:
        ed = []
        for r in active:
            if r.feature is None:
                continue
            have = fb.values(alg, r.feature) & set(r.values)
            helps_in = (r.kind == "gate" and not have) or (r.kind == "score" and r.weight > 0 and not have)
            hurts_in = r.kind == "score" and r.weight < 0 and have
            if goal == "in":
                if helps_in:
                    ed += [Edit("knowledge", "add_fact", f"{alg}.{r.feature}", v) for v in r.values
                           if plausible_add(fb, alg, r.feature, v)][:1]
                if hurts_in:
                    ed += [Edit("knowledge", "remove_fact", f"{alg}.{r.feature}", v) for v in have]
            else:
                if r.kind == "gate" and have:
                    ed += [Edit("knowledge", "remove_fact", f"{alg}.{r.feature}", v) for v in have]
                if r.kind == "score" and r.weight > 0 and have:
                    ed += [Edit("knowledge", "remove_fact", f"{alg}.{r.feature}", v) for v in have]
                if r.kind == "score" and r.weight < 0 and not have and plausible_add(fb, alg, r.feature, r.values[0]):
                    ed.append(Edit("knowledge", "add_fact", f"{alg}.{r.feature}", r.values[0]))
        if goal == "in" and s_alg is not None:
            above = [a for a, v in scores.items() if a != alg and v >= s_alg - 1e-9]
            if len(above) <= k + 2:
                for s in out.ranking:
                    if s.alg in above:
                        for c in s.contributions:
                            if c.fact is not None and c.weight > 0:
                                ed.append(Edit("knowledge", "remove_fact", f"{c.fact.alg}.{c.fact.feature}", c.fact.value))
        pool["knowledge"] = list(dict.fromkeys(ed))
    if "adapter" in layers:
        ents = native_entries(key) if ruleset == "native" else entries_for(key)
        pool["adapter"] = [Edit("adapter", "disable_entry", e.id) for e in ents]
    if "rule" in layers:
        ed = [Edit("rule", "delete_rule", r.id) for r in active if r.feature is not None]
        for r in active:
            if r.kind == "score" and r.feature is not None:
                ed += [Edit("rule", "scale_rule", r.id, f) for f in (2.0, 3.0, -1.0)]
        pool["rule"] = ed
    if "input" in layers:
        ed = []
        for dim, vals in dimensions().items():
            for v in vals:
                if v != problem.p(dim):
                    ed.append(Edit("input", "set_dim", dim, v))
        pool["input"] = ed
    return pool


def why_not(ruleset, key, problem, alg, k=5, goal="in", layers=LAYERS, max_size=None,
            base_prog=None, base_fb=None, max_solutions=3) -> dict:
    """Subset-minimal edit sets per layer that make ``alg`` guaranteed in (goal='in')
    or impossible in (goal='out') the top-k. Searched by increasing size."""
    max_size = max_size or {"knowledge": 3, "adapter": 2, "rule": 2, "input": 2}
    t0 = time.perf_counter()
    base = run(ruleset, key, problem, (), base_prog, base_fb)
    if _target_met(base, alg, k, goal):
        return {"alg": alg, "goal": goal, "already": True, "layers": {}}
    pool = edit_pool(ruleset, key, problem, alg, k, goal, layers, base_prog, base_fb)
    res, checked = {}, 0
    for layer in layers:
        sols = []
        cand = pool.get(layer, [])
        for size in range(1, max_size.get(layer, 2) + 1):
            for combo in itertools.combinations(cand, size):
                if any(set(s) <= set(combo) for s in sols):
                    continue
                if layer == "input" and len({e.target for e in combo}) < size:
                    continue
                if layer == "rule" and len({e.target for e in combo}) < size:
                    continue
                checked += 1
                out = run(ruleset, key, problem, combo, base_prog, base_fb)
                if _target_met(out, alg, k, goal):
                    sols.append(combo)
                    if len(sols) >= max_solutions:
                        break
            if sols:
                break           # keep only minimum-cardinality solutions
        res[layer] = [[e.describe() for e in s] for s in sols]
    return {"alg": alg, "goal": goal, "already": False, "layers": res,
            "min_size": {l: (len(v[0]) if v else None) for l, v in res.items()},
            "oracle_calls": checked, "seconds": round(time.perf_counter() - t0, 3)}


# ------------------------------------------------------------------------ what-if

def what_if(ruleset, key, problem, k=5, **dims) -> dict:
    before = run(ruleset, key, problem)
    edits = tuple(Edit("input", "set_dim", d, v) for d, v in dims.items())
    after = run(ruleset, key, problem, edits)
    b_set, a_set = set(before.possible_topk(k)), set(after.possible_topk(k))
    return {"change": dims, "rules_on": sorted(set(after.active_rules) - set(before.active_rules)),
            "rules_off": sorted(set(before.active_rules) - set(after.active_rules)),
            "entered": sorted(a_set - b_set), "left": sorted(b_set - a_set),
            "top_before": [(s.alg, s.score) for s in before.ranking[:k]],
            "top_after": [(s.alg, s.score) for s in after.ranking[:k]]}

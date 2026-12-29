"""Test-case-driven diagnosis over the four pipeline layers.

A *system* is one pipeline cell with an optional set of deviations (used both for
real systems, with no deviation, and for fault-injected systems). Test cases are
ranked-output assertions:
  in(p, a)   a is guaranteed in the top-k for problem p (under every tie order)
  out(p, a)  a cannot appear in the top-k for p
A *diagnosis* is a single component change (knowledge fact, adapter entry, rule
weight, or one problem's input reading) after which every test case passes. This
is consistency-based diagnosis (Reiter 1987) with fault modes, restricted to
single faults, with candidates ranked by parsimony: the repair that changes the
fewest other top-k sets is preferred.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, replace

from .adapters import build_featurebase, entries_for, native_entries
from .explain import plausible_add
from .features import Fact, FeatureBase
from .native import program as native_program
from .problems import benchmark, derive_inputs
from .rules import Outcome, Program, evaluate
from .shared_rules import PROGRAM as SHARED


@functools.lru_cache(maxsize=4096)
def _fb(ruleset: str, key: str, disabled: frozenset) -> FeatureBase:
    ents = native_entries(key) if ruleset == "native" else entries_for(key)
    return build_featurebase(key, entries=ents, disabled=disabled)


def entries(ruleset, key):
    return native_entries(key) if ruleset == "native" else entries_for(key)


@dataclass(frozen=True)
class System:
    ruleset: str
    key: str
    disabled: frozenset = frozenset()
    add: frozenset = frozenset()
    rem: frozenset = frozenset()
    scale: tuple = ()                       # ((rule id, factor), ...)
    misread: tuple = ()                     # ((problem id, dim, value), ...)

    def program(self) -> Program:
        prog = native_program(self.key) if self.ruleset == "native" else SHARED
        for rid, f in self.scale:
            r = prog.rule(rid)
            prog = prog.replaced(replace(r, weight=r.weight * f)) if f != 0 else prog.without(rid)
        return prog

    def featurebase(self) -> FeatureBase:
        fb = _fb(self.ruleset, self.key, self.disabled)
        return fb.with_edits(self.add, self.rem) if (self.add or self.rem) else fb

    def outcome(self, problem, prog=None, fb=None) -> Outcome:
        pr = problem
        changes = {d: v for pid, d, v in self.misread if pid == problem.id}
        if changes:
            pr = problem.with_profile(**changes)
        return evaluate(prog or self.program(), fb or self.featurebase(), derive_inputs(pr), problem.id)

    def run(self, problems) -> dict[str, Outcome]:
        prog, fb = self.program(), self.featurebase()
        return {p.id: self.outcome(p, prog, fb) for p in problems}


@dataclass(frozen=True)
class Test:
    kind: str       # in | out
    problem: str
    alg: str

    def passes(self, out: Outcome, k: int) -> bool:
        b = out.rank_bounds(self.alg)
        if self.kind == "in":
            return b is not None and b[1] <= k
        return b is None or b[0] > k


@dataclass(frozen=True)
class Repair:
    layer: str
    op: str
    target: str
    value: object = None

    def apply(self, s: System) -> System:
        if self.op == "remove_fact":
            f = _fact(self.target, self.value)
            return replace(s, rem=s.rem | {f}, add=s.add - {f})
        if self.op == "add_fact":
            f = _fact(self.target, self.value)
            return replace(s, add=s.add | {f}, rem=s.rem - {f})
        if self.op == "toggle_entry":
            d = s.disabled - {self.target} if self.target in s.disabled else s.disabled | {self.target}
            return replace(s, disabled=d)
        if self.op == "scale_rule":
            return replace(s, scale=s.scale + ((self.target, self.value),))
        if self.op == "set_dim":
            pid, dim = self.target.split(":", 1)
            return replace(s, misread=tuple(m for m in s.misread if not (m[0] == pid and m[1] == dim)) + ((pid, dim, self.value),))
        raise ValueError(self.op)

    def component(self) -> str:
        if self.layer == "knowledge":
            return f"knowledge:{self.target}={self.value}"
        if self.layer == "input":
            return f"input:{self.target}"
        return f"{self.layer}:{self.target}"


def _fact(target, value) -> Fact:
    alg, feat = target.split(".", 1)
    return Fact(alg, feat, value)


def tests_from(problems, outcomes: dict[str, Outcome], k: int, reference: dict[str, Outcome] | None = None):
    """Golden tests: what the reference (clean) system guarantees, plus observed
    intrusions of the system under test that the reference rules out."""
    tests = []
    ref = reference or outcomes
    for p in problems:
        for a in ref[p.id].guaranteed_topk(k):
            tests.append(Test("in", p.id, a))
        if reference is not None:
            for a in set(outcomes[p.id].possible_topk(k)) - set(ref[p.id].possible_topk(k)):
                tests.append(Test("out", p.id, a))
    return tests


def failing(tests, outcomes, k):
    return [t for t in tests if not t.passes(outcomes[t.problem], k)]


def candidate_repairs(s: System, fail: list[Test], outcomes: dict[str, Outcome], k: int, problems_by_id) -> list[Repair]:
    prog, fb = s.program(), s.featurebase()
    fprobs = sorted({t.problem for t in fail})
    algs = {t.alg for t in fail}
    for pid in fprobs:
        algs |= {x.alg for x in outcomes[pid].ranking[: k + 3]}
    feats = {(r.feature, v) for r in prog.rules if r.feature for v in r.values}
    reps = []
    for a in sorted(algs):
        for f in sorted(fb.facts(), key=lambda x: x.key()):
            if f.alg == a:
                reps.append(Repair("knowledge", "remove_fact", f"{a}.{f.feature}", f.value))
        for feat, v in sorted(feats, key=str):
            if not fb.has(a, feat, v) and plausible_add(fb, a, feat, v) and a in fb.candidates:
                reps.append(Repair("knowledge", "add_fact", f"{a}.{feat}", v))
    for e in entries(s.ruleset, s.key):
        reps.append(Repair("adapter", "toggle_entry", e.id))
    for r in prog.rules:
        if r.kind == "score" and r.feature is not None:
            for fct in (-1.0, 3.0, 1 / 3, 0.0):
                reps.append(Repair("rule", "scale_rule", r.id, fct))
    from .problems import dimensions
    for pid in fprobs:
        p = problems_by_id[pid]
        cur = dict(p.profile)
        for m in s.misread:
            if m[0] == pid:
                cur[m[1]] = m[2]
        for dim, vals in dimensions().items():
            for v in vals:
                if v != cur[dim]:
                    reps.append(Repair("input", "set_dim", f"{pid}:{dim}", v))
    return reps


def diagnose(s: System, tests: list[Test], k: int = 5, problems=None, max_report: int = 10) -> dict:
    problems = problems or benchmark()
    pbi = {p.id: p for p in problems}
    t0 = time.perf_counter()
    base = s.run(problems)
    fail = failing(tests, base, k)
    if not fail:
        return {"failing": 0, "diagnoses": [], "seconds": 0.0}
    fprobs = [pbi[pid] for pid in sorted({t.problem for t in fail})]
    cands = candidate_repairs(s, fail, base, k, pbi)
    found = []
    for rep in cands:
        s2 = rep.apply(s)
        prog, fb = s2.program(), s2.featurebase()
        quick = {p.id: s2.outcome(p, prog, fb) for p in fprobs}
        if any(not t.passes(quick[t.problem], k) for t in fail):
            continue
        full = dict(base)
        if rep.layer == "input":
            full.update(quick)
        else:
            full = {p.id: s2.outcome(p, prog, fb) for p in problems}
        if failing(tests, full, k):
            continue
        collateral = sum(1 for pid in full if set(full[pid].possible_topk(k)) != set(base[pid].possible_topk(k))
                         and pid not in quick)
        found.append((collateral, rep))
    order = {"knowledge": 0, "adapter": 1, "rule": 2, "input": 3}
    found.sort(key=lambda x: (x[0], order[x[1].layer], x[1].component()))
    return {"failing": len(fail), "n_candidates": len(cands), "n_diagnoses": len(found),
            "diagnoses": [{"component": r.component(), "layer": r.layer, "op": r.op, "collateral": c}
                          for c, r in found[:max_report]],
            "all_components": [r.component() for _, r in found],
            "layers_present": sorted({r.layer for _, r in found}),
            "seconds": round(time.perf_counter() - t0, 2)}

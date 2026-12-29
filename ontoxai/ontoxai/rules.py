"""Rule programs: additive scoring with gates, evaluated with full provenance.

A program is a list of rules. Each rule is active for a problem when all of its
input conditions hold. An active *gate* rule removes candidates that lack one of
its feature values (closed-world, as in SPARQL). An active *score* rule adds its
weight to candidates holding one of its feature values (a ``None`` feature is a
constant applied to every candidate). The same engine runs the first author's
native rules (transliterated and checked against her SPARQL) and the frozen
shared rules, so the rule factor is the only thing that changes between them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .features import Fact, FeatureBase


@dataclass(frozen=True)
class Rule:
    id: str
    kind: str                                   # "gate" | "score"
    feature: str | None
    values: tuple
    weight: float = 0.0
    when: tuple[tuple[str, tuple], ...] = ()    # (input name, allowed values)
    source: str = ""
    text: str = ""

    def active(self, inputs: dict) -> bool:
        return all(inputs.get(k) in vals for k, vals in self.when)


@dataclass(frozen=True)
class Program:
    id: str
    rules: tuple[Rule, ...]
    doc: str = ""

    def rule(self, rid: str) -> Rule:
        return next(r for r in self.rules if r.id == rid)

    def without(self, rid: str) -> "Program":
        return Program(self.id, tuple(r for r in self.rules if r.id != rid), self.doc)

    def replaced(self, new: Rule) -> "Program":
        return Program(self.id, tuple(new if r.id == new.id else r for r in self.rules), self.doc)


@dataclass
class Contribution:
    rule: str
    weight: float
    fact: Fact | None


@dataclass
class Scored:
    alg: str
    score: float
    contributions: list[Contribution]


@dataclass
class Outcome:
    problem: str
    ranking: list[Scored]                       # sorted by score desc, then id (display order only)
    excluded: dict[str, list[str]]              # alg -> failed gate rule ids
    active_rules: list[str]
    inputs: dict = field(default_factory=dict)

    def scores(self) -> dict[str, float]:
        return {s.alg: s.score for s in self.ranking}

    def rank_bounds(self, alg: str) -> tuple[int, int] | None:
        sc = self.scores()
        if alg not in sc:
            return None
        v = sc[alg]
        greater = sum(1 for x in sc.values() if x > v + 1e-9)
        equal = sum(1 for x in sc.values() if abs(x - v) <= 1e-9)
        return greater + 1, greater + equal

    def guaranteed_topk(self, k: int) -> list[str]:
        return [a for a in self.scores() if self.rank_bounds(a)[1] <= k]

    def possible_topk(self, k: int) -> list[str]:
        return [a for a in self.scores() if self.rank_bounds(a)[0] <= k]

    def p_in_topk(self, alg: str, k: int) -> float:
        b = self.rank_bounds(alg)
        if b is None:
            return 0.0
        best, worst = b
        if worst <= k:
            return 1.0
        if best > k:
            return 0.0
        return (k - best + 1) / (worst - best + 1)

    def kth_threshold(self, k: int) -> float | None:
        vals = sorted(self.scores().values(), reverse=True)
        return vals[k - 1] if len(vals) >= k else None


def evaluate(program: Program, fb: FeatureBase, inputs: dict, problem_id: str = "") -> Outcome:
    active = [r for r in program.rules if r.active(inputs)]
    gates = [r for r in active if r.kind == "gate"]
    scorers = [r for r in active if r.kind == "score"]
    ranking, excluded = [], {}
    for alg in fb.candidates:
        failed = [g.id for g in gates if not (fb.values(alg, g.feature) & set(g.values))]
        if failed:
            excluded[alg] = failed
            continue
        contribs, total = [], 0.0
        for r in scorers:
            if r.feature is None:
                contribs.append(Contribution(r.id, r.weight, None))
                total += r.weight
                continue
            hit = sorted(fb.values(alg, r.feature) & set(r.values), key=str)
            if hit:
                contribs.append(Contribution(r.id, r.weight, Fact(alg, r.feature, hit[0])))
                total += r.weight
        ranking.append(Scored(alg, round(total, 6), contribs))
    ranking.sort(key=lambda s: (-s.score, s.alg))
    return Outcome(problem_id, ranking, excluded, [r.id for r in active], inputs)

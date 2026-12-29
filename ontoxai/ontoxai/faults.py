"""Fault injection: plant one known fault in a clean pipeline, observe, diagnose.

Ground truth is the planted component, so this measures the diagnoser without any
dependence on the provisional reference labels.
"""

from __future__ import annotations

import random

from .diagnose import System, diagnose, entries, failing, tests_from
from .explain import plausible_add
from .features import Fact
from .problems import benchmark, dimensions

LAYER_ORDER = ("knowledge", "adapter", "rule", "input")


def sample_faults(clean: System, n_per_layer: int, rng: random.Random, k: int = 5):
    problems = benchmark()
    prog, fb = clean.program(), clean.featurebase()
    clean_out = clean.run(problems)
    used = set()
    for o in clean_out.values():
        for s in o.ranking[: k + 5]:
            for c in s.contributions:
                if c.fact is not None:
                    used.add(c.fact)
    used = sorted(used, key=lambda f: f.key())
    feats = sorted({(r.feature, v) for r in prog.rules if r.feature for v in r.values}, key=str)
    ents = [e.id for e in entries(clean.ruleset, clean.key)]
    srules = [r.id for r in prog.rules if r.kind == "score" and r.feature is not None]
    faults = []
    pool_k = []
    for f in used:
        pool_k.append(("remove", f))
    for _ in range(400):
        a = rng.choice(fb.candidates)
        feat, v = rng.choice(feats)
        if not fb.has(a, feat, v) and plausible_add(fb, a, feat, v):
            pool_k.append(("add", Fact(a, feat, v)))
    rng.shuffle(pool_k)
    for kind, f in pool_k[: n_per_layer * 3]:
        if kind == "remove":
            faults.append(("knowledge", System(**{**clean.__dict__, "rem": clean.rem | {f}}),
                           f"knowledge:{f.alg}.{f.feature}={f.value}"))
        else:
            faults.append(("knowledge", System(**{**clean.__dict__, "add": clean.add | {f}}),
                           f"knowledge:{f.alg}.{f.feature}={f.value}"))
    for e in rng.sample(ents, min(len(ents), n_per_layer * 2)):
        faults.append(("adapter", System(**{**clean.__dict__, "disabled": clean.disabled | {e}}), f"adapter:{e}"))
    for _ in range(n_per_layer * 2):
        r = rng.choice(srules)
        f = rng.choice((-1.0, 3.0))
        faults.append(("rule", System(**{**clean.__dict__, "scale": ((r, f),)}), f"rule:{r}"))
    dims = dimensions()
    for _ in range(n_per_layer * 2):
        p = rng.choice(problems)
        d = rng.choice(sorted(dims))
        v = rng.choice([x for x in dims[d] if x != p.p(d)])
        faults.append(("input", System(**{**clean.__dict__, "misread": ((p.id, d, v),)}), f"input:{p.id}:{d}"))
    return faults, clean_out


def run_injection(ruleset: str, key: str, n_per_layer: int = 10, seed: int = 0, k: int = 5) -> list[dict]:
    rng = random.Random(f"{seed}-{ruleset}-{key}")
    clean = System(ruleset, key)
    problems = benchmark()
    faults, clean_out = sample_faults(clean, n_per_layer, rng, k)
    per_layer = {l: 0 for l in LAYER_ORDER}
    rows = []
    for layer, faulty, truth in faults:
        if per_layer[layer] >= n_per_layer:
            continue
        out = faulty.run(problems)
        tests = tests_from(problems, out, k, reference=clean_out)
        if not failing(tests, out, k):
            rows.append({"ruleset": ruleset, "ontology": key, "layer": layer, "truth": truth, "detected": False})
            continue
        per_layer[layer] += 1
        d = diagnose(faulty, tests, k, problems)
        comps = d["all_components"]
        top = d["diagnoses"][0] if d["diagnoses"] else None
        rows.append({
            "ruleset": ruleset, "ontology": key, "layer": layer, "truth": truth, "detected": True,
            "failing_tests": d["failing"], "n_diagnoses": d["n_diagnoses"],
            "truth_in_set": truth in comps, "truth_rank": (comps.index(truth) + 1) if truth in comps else None,
            "top1": top["component"] if top else None, "top1_layer": top["layer"] if top else None,
            "layers_present": d["layers_present"], "seconds": d["seconds"]})
    return rows

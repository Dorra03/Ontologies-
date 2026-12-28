"""Evaluation of the explanation layer and the final recommendation.

``python -m ontoxai.experiments <name> ...`` (or ``all``) writes results/<name>.json:

  explanations  why / why-not / what-if over every problem, ontology and rule set
  faults        planted single faults in each layer; does diagnosis find them?
  final         the combined recommendation: fusion baseline, CV weights, calibration
  parameters    parameter guidance available for the final picks

Every run is wrapped in SourceGuard: if any ontology or query file changes while an
experiment runs, the run fails.
"""

from __future__ import annotations

import itertools
import json
import statistics as st
import sys
import time

from .adapters import canonical_ids, entries_for
from .explain import LAYERS, Edit, run as xrun, what_if, why, why_not
from .faults import run_injection
from .final import combine
from .parameters import coverage, guidance
from .metrics import evaluate_outcome, labels_for
from .problems import benchmark, by_id
from .recommend import RULESETS, pipeline, recommend
from .rules import Outcome, Scored
from .sources import CONDITIONS, SourceGuard, fingerprint, write_result
from . import stats


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 4) if xs else None


def exp_explanations(k=5):
    P = benchmark()
    rows_why, rows_wn, rows_wi = [], [], []
    for rs in RULESETS:
        for key in CONDITIONS:
            prog, fb = pipeline(rs, key)
            for p in P:
                o = recommend(rs, key, p)
                lab = labels_for(p)
                for a in o.guaranteed_topk(k):
                    t0 = time.perf_counter()
                    w = why(rs, key, p, a, k)
                    dt = time.perf_counter() - t0
                    dec = [c for c in w["contributions"] if c["decisive"]]
                    # necessity: drop the decisive facts and re-run
                    edits = tuple(Edit("knowledge", "remove_fact", c["fact"].split("=")[0], _val(c["fact"])) for c in dec)
                    o2 = xrun(rs, key, p, edits)
                    b2 = o2.rank_bounds(a)
                    necessary = b2 is None or b2[1] > k
                    rows_why.append({"cell": f"{rs}:{key}", "problem": p.id, "alg": a, "label": lab[a],
                                     "decisive_size": w["decisive_size"], "n_contributions": w["n_contributions"],
                                     "decisive_inferred": sum(1 for c in dec if c["inferred"]),
                                     "decisive_interpretive": sum(1 for c in dec if any(m in INTERPRETIVE for m in c["mapping"])),
                                     "triples": sum(len(c["triples"]) for c in dec),
                                     "with_provenance": all(c["triples"] for c in dec),
                                     "necessary": necessary, "seconds": dt})
                # why-not for the best relevant catalogue member that is not guaranteed
                cands = [s.alg for s in o.ranking if lab[s.alg] == "R" and s.alg not in o.guaranteed_topk(k)]
                cands += [a for a in fb.candidates if lab[a] == "R" and a in o.excluded]
                if cands:
                    a = cands[0]
                    wn = why_not(rs, key, p, a, k)
                    rows_wn.append({"cell": f"{rs}:{key}", "problem": p.id, "alg": a,
                                    "excluded": a in o.excluded, "min_size": wn.get("min_size"),
                                    "example": {l: (v[0] if v else None) for l, v in wn.get("layers", {}).items()},
                                    "oracle_calls": wn.get("oracle_calls"), "seconds": wn.get("seconds")})
                for dim, val in (("time_budget", "tight" if p.p("time_budget") != "tight" else "generous"),
                                 ("objective", "multi" if p.p("objective") == "single" else "single"),
                                 ("constraints", "hard" if p.p("constraints") != "hard" else "none")):
                    wi = what_if(rs, key, p, k, **{dim: val})
                    rows_wi.append({"cell": f"{rs}:{key}", "problem": p.id, "dim": dim, "value": val,
                                    "changed": bool(wi["entered"] or wi["left"]),
                                    "n_entered": len(wi["entered"]), "rules_changed": len(wi["rules_on"]) + len(wi["rules_off"])})
    summ = {}
    for cell in sorted({r["cell"] for r in rows_why}):
        W = [r for r in rows_why if r["cell"] == cell]
        N = [r for r in rows_wn if r["cell"] == cell]
        I = [r for r in rows_wi if r["cell"] == cell]
        dec_total = sum(r["decisive_size"] for r in W) or 1
        summ[cell] = {
            "n_why": len(W),
            "E1_provenance_complete": _mean([float(r["with_provenance"]) for r in W]),
            "E2_decisive_size": _mean([r["decisive_size"] for r in W]),
            "E2_contributions": _mean([r["n_contributions"] for r in W]),
            "E3_inferred_share": round(sum(r["decisive_inferred"] for r in W) / dec_total, 4),
            "E3_interpretive_share": round(sum(r["decisive_interpretive"] for r in W) / dec_total, 4),
            "E4_necessity": _mean([float(r["necessary"]) for r in W]),
            "n_whynot": len(N),
            **{f"E5_answerable_{l}": _mean([float(r["min_size"][l] is not None) for r in N]) for l in LAYERS},
            **{f"E6_min_edits_{l}": _mean([r["min_size"][l] for r in N]) for l in LAYERS},
            "E7_why_ms": _mean([1000 * r["seconds"] for r in W]),
            "E7_whynot_s": _mean([r["seconds"] for r in N]),
            "whatif_change_rate": _mean([float(r["changed"]) for r in I]),
        }
    write_result("explanations", {"summary": summ, "why": rows_why, "why_not": rows_wn, "what_if": rows_wi})
    return summ


INTERPRETIVE = {e.id for k in CONDITIONS for e in entries_for(k) if e.interpretive}


def _val(fact_key: str):
    v = fact_key.split("=", 1)[1]
    return {"True": True, "False": False}.get(v, v)


def exp_faults(n_per_layer=10, seed=0):
    rows = []
    for rs in RULESETS:
        for key in CONDITIONS:
            rows += run_injection(rs, key, n_per_layer, seed)
    summ = {}
    for cell in sorted({f"{r['ruleset']}:{r['ontology']}" for r in rows}) + ["ALL"]:
        R = [r for r in rows if cell == "ALL" or f"{r['ruleset']}:{r['ontology']}" == cell]
        for layer in ("knowledge", "adapter", "rule", "input", "any"):
            L = [r for r in R if layer == "any" or r["layer"] == layer]
            D = [r for r in L if r["detected"]]
            if not L:
                continue
            summ[f"{cell}|{layer}"] = {
                "injected": len(L), "detected": len(D),
                "detection_rate": round(len(D) / len(L), 3),
                "recall": _mean([float(r["truth_in_set"]) for r in D]),
                "top1": _mean([float(r["truth_rank"] == 1) for r in D]),
                "top3": _mean([float(r["truth_rank"] is not None and r["truth_rank"] <= 3) for r in D]),
                "layer_acc": _mean([float(r["top1_layer"] == r["layer"]) for r in D]),
                "mean_set_size": _mean([r["n_diagnoses"] for r in D]),
                "mean_seconds": _mean([r["seconds"] for r in D]),
            }
    write_result("faults", {"summary": summ, "rows": rows})
    return summ


def exp_final(k=5):
    """Evaluate the combination rule: against CombSUM score fusion, against weights
    chosen by leave-one-family-out cross-validation, top-1 quality, and calibration
    of the confidence level."""
    P = benchmark()
    allc = canonical_ids()

    def rows_for(weights, ruleset="shared", probs=P):
        out = {}
        for p in probs:
            f = combine(p, k, weights, ruleset)
            o = f.outcome()
            out[p.id] = {"k5": evaluate_outcome(p, o, k, allc), "k1": evaluate_outcome(p, o, 1, allc), "final": f}
        return out

    eq = {o: 1.0 for o in CONDITIONS}
    comb = rows_for(eq)
    # leave-one-family-out weights
    grid = [dict(zip(CONDITIONS, w)) for w in itertools.product((0.0, 0.5, 1.0), repeat=3) if any(w)]
    fam_names = sorted({p.family for p in P})
    cache = {}
    for i, w in enumerate(grid):
        r = rows_for(w)
        cache[i] = {pid: v["k5"]["nDCG"] for pid, v in r.items()}
    cv, chosen = {}, {}
    for fam in fam_names:
        train = [p.id for p in P if p.family != fam]
        best = max(range(len(grid)), key=lambda i: (st.mean(cache[i][pid] for pid in train), -i))
        chosen[fam] = grid[best]
        for p in P:
            if p.family == fam:
                cv[p.id] = cache[best][p.id]
    # standard score-fusion baselines (CombSUM of min-max normalised scores)
    def combsum(p, keys):
        tot = {}
        for kk in keys:
            sc = recommend("shared", kk, p).scores()
            lo, hi = min(sc.values()), max(sc.values())
            for a, v in sc.items():
                tot[a] = tot.get(a, 0.0) + ((v - lo) / (hi - lo) if hi > lo else 0.0)
        return Outcome(p.id, [Scored(a, round(v, 6), []) for a, v in sorted(tot.items(), key=lambda x: -x[1])], {}, [])
    fusion = {"combsum:all": {p.id: evaluate_outcome(p, combsum(p, CONDITIONS), k, allc) for p in P},
              "combsum:llm+hybrid": {p.id: evaluate_outcome(p, combsum(p, ("llm", "hybrid")), k, allc) for p in P}}
    systems = {"final:equal": {pid: v["k5"] for pid, v in comb.items()}}
    systems.update(fusion)
    top1 = {"final:equal": {pid: v["k1"] for pid, v in comb.items()}}
    table = {}
    for s_, d in systems.items():
        table[s_] = {m: _mean([d[p.id][m] for p in P]) for m in ("nDCG", "P", "P_R", "harm", "hit")}
    table["final:cv_weights"] = {"nDCG": _mean([cv[p.id] for p in P])}
    for s_, d in top1.items():
        table[s_].update({"top1_RA": _mean([d[p.id]["P"] for p in P]), "top1_R": _mean([d[p.id]["P_R"] for p in P]),
                          "top1_X": _mean([d[p.id]["harm"] for p in P])})
    tests, pv = {}, {}
    fams = [p.family for p in P]
    for other in ("combsum:all", "combsum:llm+hybrid"):
        xa, xb = [systems["final:equal"][p.id]["nDCG"] for p in P], [systems[other][p.id]["nDCG"] for p in P]
        t = stats.wilcoxon(xa, xb)
        t["cluster"] = stats.cluster_test(xa, xb, fams)
        tests[f"final:equal vs {other}"] = t
        pv[f"final:equal vs {other}"] = t["p"]
    t = stats.wilcoxon([systems["final:equal"][p.id]["nDCG"] for p in P], [cv[p.id] for p in P])
    tests["final:equal vs final:cv_weights"] = t
    pv["final:equal vs final:cv_weights"] = t["p"]
    adj = stats.holm(pv)
    for n_ in tests:
        tests[n_]["p_holm"] = adj[n_]
    # confidence calibration over the final top-k items
    calib = {}
    for pid, v in comb.items():
        lab = labels_for(by_id()[pid])
        for it in v["final"].items[:k]:
            c = calib.setdefault(it.confidence, {"n": 0, "RA": 0, "R": 0, "X": 0})
            c["n"] += 1
            c["RA"] += lab[it.alg] in ("R", "A")
            c["R"] += lab[it.alg] == "R"
            c["X"] += lab[it.alg] == "X"
    for c in calib.values():
        for m in ("RA", "R", "X"):
            c[m + "_rate"] = round(c[m] / c["n"], 3) if c["n"] else None
    picks = [{"problem": pid, "pick": v["final"].pick.alg if v["final"].pick else None,
              "confidence": v["final"].pick.confidence if v["final"].pick else None,
              "label": labels_for(by_id()[pid])[v["final"].pick.alg] if v["final"].pick else None}
             for pid, v in comb.items()]
    write_result("final", {"table": table, "tests": tests, "calibration": calib,
                           "cv_chosen_weights": chosen, "picks": picks})
    return table, calib


def exp_parameters():
    """Parameter guidance the ontologies give for the final picks (read-only)."""
    cov = coverage()
    picks = {}
    for p in benchmark():
        f = combine(p)
        if f.pick is None:
            continue
        g = guidance(f.pick.alg)
        picks[p.id] = {"pick": f.pick.alg, "named": len(g["merged"]),
                       "algorithm_level": sum(1 for m in g["merged"] if not m["family_only"]),
                       "with_value": sum(1 for m in g["merged"] if m["values"])}
    n = len(picks)
    summ = {"coverage": cov, "n_picks": n,
            "picks_any_param": sum(1 for v in picks.values() if v["named"]),
            "picks_algorithm_param": sum(1 for v in picks.values() if v["algorithm_level"]),
            "picks_with_value": sum(1 for v in picks.values() if v["with_value"]),
            "distinct_picks": len({v["pick"] for v in picks.values()})}
    write_result("parameters", {"summary": summ, "picks": picks})
    return summ


EXPERIMENTS = {"explanations": exp_explanations, "faults": exp_faults,
               "final": exp_final, "parameters": exp_parameters}


def main(names):
    names = list(EXPERIMENTS) if names in ([], ["all"]) else names
    with SourceGuard():
        write_result("source_fingerprint", fingerprint())
        for n in names:
            t0 = time.time()
            res = EXPERIMENTS[n]()
            print(f"== {n} ({time.time() - t0:.0f}s)")
            print(json.dumps(res, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main(sys.argv[1:])

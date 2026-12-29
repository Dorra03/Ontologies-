import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ontoxai import sources
from ontoxai.diagnose import System, diagnose
from ontoxai.diagnose import tests_from as make_tests
from ontoxai.explain import Edit, run, why, why_not
from ontoxai.metrics import position_probs
from ontoxai.native import run_program, run_sparql, verify
from ontoxai.problems import benchmark, by_id
from ontoxai.recommend import recommend
from ontoxai.rules import Outcome, Scored
from ontoxai.study import krippendorff_alpha
from ontoxai.sources import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]


def test_freeze_hashes_match():
    text = (ROOT / "data" / "FREEZE.md").read_text(encoding="utf-8")
    for path, digest in re.findall(r"\| (\S+) \| ([0-9a-f]{64}) \|", text):
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def test_only_three_conditions():
    assert sources.CONDITIONS == ("manual", "llm", "hybrid")
    assert set(sources.ONTOLOGIES) == {"manual", "llm", "hybrid"}


def test_source_guard_detects_change(tmp_path, monkeypatch):
    src = sources.source_root()
    for f in sources.guarded_files():
        dest = tmp_path / f.relative_to(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest)
    monkeypatch.setenv("ONTOXAI_SOURCE", str(tmp_path))
    with pytest.raises(sources.SourceModified):
        with sources.SourceGuard():
            (tmp_path / "MHv4.ttl").write_text("# changed", encoding="utf-8")


def test_native_program_equals_sparql_llm():
    r = verify("llm")
    assert r["n_mismatches"] == 0 and not r["unknown_individuals"]


def test_native_program_equals_sparql_hybrid_subset():
    probs = [by_id()[i] for i in ("C5", "S3", "F2", "D3")]
    sp = run_sparql("hybrid", probs)
    pr = run_program("hybrid", probs)
    for p in probs:
        assert sp[p.id] == pr[p.id].scores()


def test_tie_expectation():
    o = Outcome("x", [Scored(a, 0.0, []) for a in "ABCD"], {}, [])
    pp = position_probs(o, 2)
    assert all(abs(v[0] - 0.5) < 1e-12 for v in pp.values())
    assert o.guaranteed_topk(2) == [] and len(o.possible_topk(2)) == 4


def test_why_not_edits_are_oracle_valid():
    p = by_id()["C3"]
    res = why_not("shared", "hybrid", p, "TS", 5)
    assert any(res["layers"].values())
    for layer, sols in res["layers"].items():
        for sol in sols:
            edits = []
            for d in sol:
                lay, rest = d.split(":", 1)
                op, arg = rest[:-1].split("(", 1)
                tgt, _, val = arg.partition("=")
                v = {"True": True, "False": False}.get(val, val)
                if op == "scale_rule":
                    v = float(val)
                edits.append(Edit(lay, op, tgt, v if val else None))
            out = run("shared", "hybrid", p, tuple(edits))
            assert out.rank_bounds("TS")[1] <= 5


def test_why_decisive_set_is_sufficient():
    p = by_id()["C3"]
    o = recommend("shared", "hybrid", p)
    a = o.guaranteed_topk(5)[0]
    w = why("shared", "hybrid", p, a, 5)
    assert w["status"] == "guaranteed"
    assert all(c["triples"] for c in w["contributions"])


def test_diagnosis_localises_planted_fact():
    clean = System("shared", "llm")
    P = benchmark()
    ref = clean.run(P)
    f = next(c.fact for o in ref.values() for s in o.ranking[:3] for c in s.contributions if c.fact is not None)
    faulty = System("shared", "llm", rem=frozenset({f}))
    out = faulty.run(P)
    tests = make_tests(P, out, 5, reference=ref)
    d = diagnose(faulty, tests, 5, P)
    if d["failing"]:
        assert f"knowledge:{f.alg}.{f.feature}={f.value}" in d["all_components"]


def test_krippendorff_alpha_bounds():
    assert krippendorff_alpha(np.array([[1, 2, 3], [1, 2, 3]], float)) == 1.0
    assert krippendorff_alpha(np.array([[1, 2, 3, 4], [4, 3, 2, 1]], float)) < 0


def test_final_combination_is_deterministic_and_explained():
    from ontoxai.final import combine, explain_pick
    p = by_id()["S3"]
    a, b = combine(p), combine(p)
    assert [i.alg for i in a.items[:5]] == [i.alg for i in b.items[:5]]
    assert a.pick.alg == "TS" and a.pick.confidence == "high"
    assert len(a.pick.guaranteed_in) >= 2
    S = [i.S for i in a.items]
    assert S == sorted(S, reverse=True)
    e = explain_pick(a)
    assert set(e["per_ontology"]) == set(CONDITIONS)
    assert all(v["why"]["contributions"] for v in e["per_ontology"].values() if v.get("supports"))


def test_confidence_levels():
    from ontoxai.final import _confidence
    assert _confidence(2, 2) == "high"
    assert _confidence(1, 1) == "medium" and _confidence(0, 2) == "medium"
    assert _confidence(0, 1) == "low"


def test_tool_api_recommend_and_whynot():
    from ontoxai.app import api_recommend, api_whynot
    p = by_id()["S3"]
    r = api_recommend({"profile": dict(p.profile)})
    assert r["pick"]["alg"] == "TS" and set(r["per_ontology"]) == set(CONDITIONS)
    w = api_whynot({"profile": dict(p.profile), "alg": "SA"})
    assert w["per_ontology"]["llm"]["note"] == "already in the top 5"
    assert any(f["layer"] == "knowledge" for f in w["per_ontology"]["manual"]["fixes"])


def test_tool_rejects_invalid_profile():
    import pytest
    from ontoxai.final import problem_from_profile
    p = dict(by_id()["S3"].profile)
    p["objective"] = "many"
    with pytest.raises(ValueError):
        problem_from_profile(p)


def test_cluster_test_exact_minimum_and_sign():
    from ontoxai.stats import cluster_test
    fam = [f"F{i // 6}" for i in range(48)]
    a = [1.0] * 48
    b = [0.0] * 48
    r = cluster_test(a, b, fam)
    assert r["mean_diff"] == 1.0 and abs(r["p_cluster"] - 2 / 2 ** 8) < 1e-12
    r0 = cluster_test(a, a, fam)
    assert r0["p_cluster"] == 1.0


def test_parameter_guidance_is_read_not_invented():
    from ontoxai.parameters import guidance
    g = guidance("GA")
    vals = {m["name"]: m["values"] for m in g["merged"]}
    assert vals.get("Mutation rate") == {"llm": "0.01"}
    assert all(set(v) <= {"llm"} for v in vals.values())  # only the LLM ontology states values
    assert guidance("TS")["merged"] == []


def test_contribution_numbers_match_results():
    """Every number reported in paper/contribution.tex comes from results/."""
    import json

    tex = (ROOT / "paper" / "contribution.tex").read_text(encoding="utf-8")
    res = lambda n: json.loads((ROOT / "results" / f"{n}.json").read_text(encoding="utf-8"))
    rng = lambda xs, f="{:.1f}": f"{f.format(min(xs))}--{f.format(max(xs))}"

    e = res("explanations")
    W, S = e["why"], {c: v for c, v in e["summary"].items() if c.startswith("shared:")}
    fin, flt, par = res("final"), res("faults")["summary"]["ALL|any"], res("parameters")["summary"]
    t, cal = fin["table"], fin["calibration"]
    vs = fin["tests"]["final:equal vs combsum:all"]
    expected = [
        f"$n={len(W)}$) & {sum(r['with_provenance'] for r in W) / len(W):.2f}",
        f"top 5 & {sum(r['necessary'] for r in W) / len(W):.2f}",
        f"(common rules) & {rng([v['E2_decisive_size'] for v in S.values()])}",
        f"(common rules) & {rng([v['E5_answerable_knowledge'] for v in S.values()], '{:.2f}')}",
        f"(common rules) & {rng([v['E6_min_edits_knowledge'] for v in S.values()])}",
        f"combined list & {t['final:equal']['nDCG']:.3f}",
        f"three ontologies & {t['combsum:all']['nDCG']:.3f}",
        f"cross-validation & {t['final:cv_weights']['nDCG']:.3f}",
        f"Pick relevant or acceptable & {t['final:equal']['top1_RA']:.2f}",
        f"Pick inappropriate & {t['final:equal']['top1_X']:.2f}",
        f"($n={cal['high']['n']}$) & {cal['high']['RA_rate']:.2f}",
        f"($n={cal['medium']['n']}$) & {cal['medium']['RA_rate']:.2f}",
        f"(+{t['final:equal']['nDCG'] - t['combsum:all']['nDCG']:.3f};",
        "$p<0.001$" if vs["p"] < 0.001 else f"$p={vs['p']:.3f}$",
        f"$p={vs['cluster']['p_cluster']:.3f}$ over families",
        f"$p={fin['tests']['final:equal vs final:cv_weights']['p']:.3f}$",
        f"planted {flt['injected']} single faults", f"{flt['detected']} changed an output",
        f"diagnoses & {flt['recall']:.2f}", f"top 3 & {flt['top1']:.2f} / {flt['top3']:.2f}",
        f"ranked first & {flt['layer_acc']:.2f}",
        f"makes {par['distinct_picks']} distinct picks", f"For {par['picks_any_param']} of them",
        f"for {par['picks_with_value']} they state values",
    ]
    missing = [x for x in expected if x not in tex]
    assert not missing, missing

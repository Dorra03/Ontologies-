"""Local practitioner tool: web page + JSON API + command line.

  python -m ontoxai.app serve [--port 8765]     open http://127.0.0.1:8765
  python -m ontoxai.app recommend --example S3  (or --text "...", or --profile '{...}')

Read-only over the ontology repository, like everything else in the package.
"""

from __future__ import annotations

import argparse
import json
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .explain import why, why_not
from .parameters import guidance
from .recommend import recommend
from .final import LABELS, alternatives_if, combine, explain_pick, parse_text, problem_from_profile
from .problems import benchmark, by_id, dimensions
from .recommend import featurebase
from .shared_rules import PROGRAM as SHARED
from .sources import CONDITIONS

STATIC = Path(__file__).resolve().parent / "static"
ONTO_NAMES = {"manual": "Manual (MHv4)", "llm": "LLM-generated", "hybrid": "Hybrid (LLM-repaired)"}

# --------------------------------------------------------------- plain language

FEATURE_TEXT = {
    ("search", "population"): "is population-based",
    ("search", "trajectory"): "is a single-solution (trajectory) method",
    ("adaptive_memory", True): "uses adaptive memory",
    ("adaptive_memory", False): "uses no adaptive memory",
    ("variables", "continuous"): "handles continuous variables",
    ("variables", "discrete"): "handles discrete variables",
    ("kind", "exact"): "is an exact method",
    ("kind", "approximate"): "is an approximate method",
    ("multiobjective", True): "handles several objectives",
    ("constraint_handling", "repair"): "has a repair operator for constraints",
    ("constraint_handling", "feasibility"): "uses feasibility rules for constraints",
    ("constraint_handling", "penalty"): "handles constraints with penalties",
    ("convergence", "fast"): "converges fast",
    ("convergence", "medium"): "converges at medium speed",
    ("convergence", "slow"): "converges slowly",
    ("exploration", "high"): "explores strongly",
    ("exploration", "low"): "explores weakly",
    ("memory_footprint", "low"): "has a small memory footprint",
    ("memory_footprint", "medium"): "has a medium memory footprint",
    ("memory_footprint", "high"): "has a large memory footprint",
    ("hybrid", True): "is a hybrid of several methods",
    ("adaptive_parameters", True): "adapts its own parameters",
}
DIM_TEXT = {"variables": "decision variables", "objective": "objectives", "dimensionality": "dimensionality",
            "constraints": "constraints", "landscape": "landscape", "scale": "instance size",
            "dynamicity": "dynamics", "uncertainty": "uncertainty", "eval_cost": "evaluation cost",
            "time_budget": "time budget", "solution": "required solution", "real_time": "real-time decisions"}
RULE_TEXT = {r.id: r.text for r in SHARED.rules}
INPUT_GROUPS = {
    "Constraints": ["constraints", "solution", "time_budget", "real_time"],
    "Problem parameters": ["variables", "objective", "dimensionality", "scale", "landscape",
                           "dynamicity", "uncertainty", "eval_cost"],
}
NATIVE_RULE_TEXT = {
    "nat1.base": "Every candidate starts at 1.",
    "nat1.traj": "Native query: a time constraint favours single-solution search.",
    "nat1.pop": "Native query: without a time constraint, population search is favoured.",
    "nat1.mem_true": "Native query: hard constraints favour algorithms that use memory.",
    "nat1.mem_false": "Native query: without hard constraints, algorithms without memory are favoured.",
    "nat2.base": "Every candidate starts at 1.",
    "nat2.traj": "Native query: a real-time requirement favours trajectory search.",
    "nat2.pop": "Native query: without a real-time requirement, population search is favoured.",
    "nat2.mem_hard": "Native query: hard constraints favour a medium or high memory footprint.",
    "nat2.mem_soft": "Native query: otherwise a low memory footprint is favoured.",
}


def _val(v: str):
    return {"True": True, "False": False}.get(v, v)


def fact_text(feature: str, value) -> str:
    return FEATURE_TEXT.get((feature, value), f"has {feature} = {value}")


def edit_text(desc: str) -> dict:
    """'knowledge:add_fact(TS.variables=discrete)' -> {layer, text}"""
    layer, rest = desc.split(":", 1)
    op, arg = rest[:-1].split("(", 1)
    tgt, _, val = arg.partition("=")
    if op in ("add_fact", "remove_fact"):
        alg, feat = tgt.split(".", 1)
        t = fact_text(feat, _val(val))
        text = (f"the ontology stated that {alg} {t}" if op == "add_fact"
                else f"the ontology did not state that {alg} {t}")
    elif op == "disable_entry":
        text = f"the adapter mapping {tgt} were not used"
    elif op == "delete_rule":
        text = f"the rule \u201c{RULE_TEXT.get(tgt, tgt)}\u201d were dropped"
    elif op == "scale_rule":
        f = float(val)
        how = "reversed" if f < 0 else f"weighted \u00d7{f:g}"
        text = f"the rule \u201c{RULE_TEXT.get(tgt, tgt)}\u201d were {how}"
    elif op == "set_dim":
        text = f"your {DIM_TEXT.get(tgt, tgt)} were \u201c{val}\u201d"
    else:
        text = desc
    return {"layer": layer, "text": "if " + text}


def params_payload(alg: str) -> dict:
    gd = guidance(alg)
    rows = []
    for m in gd["merged"]:
        rows.append({"name": m["name"], "values": {ONTO_NAMES[o]: v for o, v in m["values"].items()},
                     "named_by": [ONTO_NAMES[o] for o in m["named_by"]], "family_only": m["family_only"]})
    detail = {}
    for o, v in gd["per_ontology"].items():
        detail[ONTO_NAMES[o]] = {
            "parameters": [{"name": p["name"], "level": p["level"], "value": p["value"], "interpretive": p["interpretive"],
                            "triples": [" ".join(t) for t in p["triples"]]} for p in v["parameters"]],
            "preferences": v["preferences"], "control": [c["name"] for c in v["control"]],
            "in_catalogue": v["in_catalogue"]}
    return {"rows": rows, "detail": detail,
            "has_values": any(r["values"] for r in rows), "empty": not rows and not any(d["preferences"] for d in detail.values())}


def why_payload(w: dict) -> dict:
    if w.get("status") in ("excluded", "absent"):
        return {"status": w["status"], "reasons": [], "failed_gates": [RULE_TEXT.get(g, g) for g in w.get("failed_gates", [])]}
    reasons = []
    for c in w["contributions"]:
        alg, rest = c["fact"].split(".", 1)
        feat, val = rest.split("=", 1)
        reasons.append({"rule": RULE_TEXT.get(c["rule"], NATIVE_RULE_TEXT.get(c["rule"], c["rule"])), "weight": c["weight"],
                        "fact": f"{alg} {fact_text(feat, _val(val))}", "inferred": c["inferred"],
                        "decisive": c["decisive"], "triples": [" ".join(t) for t in c["triples"]],
                        "mapping": c["mapping"]})
    return {"status": w["status"], "score": w["score"], "rank": w["rank_bounds"], "reasons": reasons}


# ------------------------------------------------------------------- API

def _problem(body: dict):
    return problem_from_profile(body["profile"], body.get("text", ""))


def api_meta(_):
    return {"dimensions": dimensions(), "dimension_text": DIM_TEXT, "groups": INPUT_GROUPS,
            "examples": [{"id": p.id, "name": p.name, "description": p.description, "profile": dict(p.profile)}
                         for p in benchmark()],
            "algorithms": [{"id": a, "label": l} for a, l in LABELS.items()],
            "ontologies": {o: ONTO_NAMES[o] for o in CONDITIONS}}


def api_parse(body):
    try:
        return parse_text(body["text"])
    except Exception as e:  # LLM not reachable
        return {"error": f"The local language model is not reachable ({e.__class__.__name__}). "
                         "Fill in the profile by hand instead."}


def api_recommend(body):
    p = _problem(body)
    f = combine(p)
    items = []
    for it in f.items[:8]:
        items.append({"alg": it.alg, "label": it.label, "S": it.S, "confidence": it.confidence,
                      "support": {o: round(v, 3) for o, v in it.support.items()}, "guaranteed_in": it.guaranteed_in})
    per = {}
    for o in CONDITIONS:
        po = f.per_ontology[o]
        tops = []
        for a in po["top"]:
            w = why("shared", o, p, a, f.k)
            tops.append({"alg": a, "label": LABELS[a], "score": po["scores"].get(a), "why": why_payload(w)})
        per[o] = {"name": ONTO_NAMES[o], "top": tops, "decisive": po["decisive"], "tie": po["tie_at_boundary"],
                  "catalogue": len(featurebase(o).candidates)}
    pick = None
    if f.pick:
        e = explain_pick(f)
        pick = {"alg": f.pick.alg, "label": f.pick.label, "confidence": f.pick.confidence,
                "supported_by": [ONTO_NAMES[o] for o in f.pick.support], "per_ontology": {}}
        for o, v in e["per_ontology"].items():
            if v.get("supports"):
                pick["per_ontology"][o] = {"supports": True, "why": why_payload(v["why"])}
            elif "reason" in v:
                pick["per_ontology"][o] = {"supports": False, "note": v["reason"]}
            else:
                lay = v["why_not"].get("layers", {})
                pick["per_ontology"][o] = {"supports": False,
                                           "fixes": [edit_text(s[0]) if len(s) == 1 else {"layer": l, "text": " and ".join(edit_text(x)["text"] for x in s)}
                                                     for l, sols in lay.items() for s in sols[:1]]}
        if e.get("contrast") and e["contrast"].get("separating_rules"):
            c = e["contrast"]
            pick["contrast"] = {"rival": c["b"], "rival_label": LABELS[c["b"]],
                                "rules": [{"rule": RULE_TEXT.get(r["rule"], r["rule"]), "pick": r["a"], "rival": r["b"]}
                                          for r in c["separating_rules"]]}
    native = {}
    for o in CONDITIONS:
        out = recommend("native", o, p)
        g = set(out.guaranteed_topk(5))
        native[o] = {"name": ONTO_NAMES[o],
                     "top": [{"alg": s.alg, "label": LABELS[s.alg], "score": s.score, "guaranteed": s.alg in g,
                              "why": why_payload(why("native", o, p, s.alg, 5))} for s in out.ranking[:5]],
                     "tied": sum(1 for s in out.ranking if out.ranking and s.score == out.ranking[min(4, len(out.ranking) - 1)].score)}
    if pick:
        pick["parameters"] = params_payload(pick["alg"])
    return {"pick": pick, "items": items, "per_ontology": per, "native": native, "if_changes": alternatives_if(f)}


def api_whynot(body):
    p = _problem(body)
    alg = body["alg"]
    out = {}
    for o in CONDITIONS:
        if alg not in featurebase(o).candidates:
            out[o] = {"name": ONTO_NAMES[o], "note": "not in this ontology's catalogue"}
            continue
        wn = why_not("shared", o, p, alg, 5, max_solutions=1)
        if wn.get("already"):
            out[o] = {"name": ONTO_NAMES[o], "note": "already in the top 5"}
            continue
        fixes = []
        for layer, sols in wn["layers"].items():
            for s in sols[:1]:
                fixes.append({"layer": layer, "text": " and ".join(edit_text(x)["text"] for x in s)})
        out[o] = {"name": ONTO_NAMES[o], "fixes": fixes,
                  "note": None if fixes else "no change of up to 3 facts or 2 rules/inputs brings it in"}
    return {"alg": alg, "label": LABELS.get(alg, alg), "per_ontology": out}


ROUTES = {"/api/meta": api_meta, "/api/parse": api_parse, "/api/recommend": api_recommend, "/api/whynot": api_whynot}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload, ctype="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/meta":
            return self._send(200, api_meta(None))
        self._send(404, {"error": "not found"})

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if not fn:
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self._send(200, fn(body))
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": f"{e.__class__.__name__}: {e}"})

    def log_message(self, fmt, *args):
        pass


def serve(port: int):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"ontoxai tool on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


def cli_recommend(args):
    if args.example:
        p = by_id()[args.example]
        prof, text = dict(p.profile), p.description
    elif args.text:
        r = parse_text(args.text)
        prof, text = r["profile"], args.text
        if r["unparsed"]:
            print("Could not read:", ", ".join(r["unparsed"]), "(defaults used)")
    else:
        prof, text = json.loads(args.profile), ""
    res = api_recommend({"profile": prof, "text": text})
    pk = res["pick"]
    print(f"\nUse: {pk['alg']} ({pk['label']})  confidence: {pk['confidence']}")
    print("Supported by:", ", ".join(pk["supported_by"]))
    for o, v in pk["per_ontology"].items():
        print(f"\n  {ONTO_NAMES[o]}:")
        if v["supports"]:
            for r in v["why"]["reasons"]:
                print(f"    {r['weight']:+g}  {r['rule']}  -> {r['fact']} ({'inferred' if r['inferred'] else 'stated'})")
        else:
            for fx in v.get("fixes", []):
                print(f"    would support it {fx['text']} [{fx['layer']}]")
            if v.get("note"):
                print("   ", v["note"])
    pr = pk["parameters"]
    print("\nParameters to set:")
    if pr["empty"]:
        print("  none of the three ontologies states parameters for this algorithm")
    for r in pr["rows"]:
        vals = ", ".join(f"{v} ({o})" for o, v in r["values"].items()) or "no value stated"
        fam = " [family-level, interpretive]" if r["family_only"] else ""
        print(f"  {r['name']:40s} {vals:28s} named by {', '.join(r['named_by'])}{fam}")
    for o, d in pr["detail"].items():
        for pref in d["preferences"]:
            print(f"  {o}: preference {pref['name']}: {pref['preferred']} ({pref['justification']})")
        if d["control"]:
            print(f"  {o}: parameter control: {', '.join(d['control'])}")
    print("\nAlternatives:")
    for it in res["items"][1:5]:
        print(f"  {it['alg']:8s} {it['label']:40s} confidence {it['confidence']}")
    for c in res["if_changes"]:
        print(f"  {c['condition']}: {c['pick']} ({c['label']})")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ontoxai.app")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8765)
    r = sub.add_parser("recommend")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--example")
    g.add_argument("--text")
    g.add_argument("--profile")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        serve(a.port)
    else:
        cli_recommend(a)


if __name__ == "__main__":
    main()

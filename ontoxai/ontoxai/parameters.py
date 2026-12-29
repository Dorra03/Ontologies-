"""Parameter guidance for a recommended algorithm, read from each ontology with provenance.

What the ontologies state (read-only):
  Manual / Hybrid  algorithm-specific parameters (``algorithmParameterOf``), family-level
                   parameters (``familyParameterOf`` pointing at a *literal* family name such as
                   "Swarm Based"), and ``Parameter_Preference`` records (``forAlgorithm``,
                   ``hasPreferredLevel``, ``hasJustification``, ``hasConfidenceLevel``, ``hasSource``).
  LLM              ``hasAlgorithmParameter`` -> parameter individual with ``parameterValue``,
                   and ``requiresParameterManipulation`` (tuning / adaptive control).

Nothing is invented: a parameter without a stated value is reported as "named, no value".
Matching a family literal to an inspiration class is an interpretive adapter step and is
flagged as such.
"""

from __future__ import annotations

import functools
import re

from rdflib import RDF, RDFS, URIRef

from .adapters import alias_table
from .graphs import frag, load, qname
from .recommend import featurebase
from .sources import CONDITIONS

# family literal (normalised) -> inspiration class fragment; interpretive
FAMILY_CLASS = {"evolution": "evolution_based", "swarm": "swarm_based", "human": "human_based",
                "music": "music_based", "math": "mathematics_based", "physics": "physical_law"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower()).replace("based", "")


def _label(g, s) -> str:
    for l in g.objects(s, RDFS.label):
        return str(l)
    return frag(s)


@functools.lru_cache(maxsize=None)
def _individuals(key):
    """canonical id -> list of ontology individuals"""
    og = load(key)
    present = og.individuals_by_fragment()
    aliases = alias_table()[key]
    out = {}
    for fr, ind in present.items():
        if fr in aliases:
            out.setdefault(aliases[fr], []).append(ind)
    return out


def _families(og, ind):
    """inspiration-family classes reachable from the individual's asserted types, with chains"""
    fams = {}
    for c in og.g.objects(ind, RDF.type):
        if not isinstance(c, URIRef):
            continue
        chains = {c: ()}
        chains.update(og.superclass_paths(c))
        for sup, chain in chains.items():
            if frag(sup) in FAMILY_CLASS.values():
                fams[frag(sup)] = ((qname(ind), "rdf:type", qname(c)),) + tuple(chain)
    return fams


def parameters_for(key: str, alg: str) -> dict:
    og = load(key)
    g = og.g
    inds = _individuals(key).get(alg, [])
    params, control, prefs = [], [], []
    for ind in inds:
        if key == "llm":
            for p in g.objects(ind, URIRef(str(og.ns) + "hasAlgorithmParameter")):
                vals = [str(v) for v in g.objects(p, URIRef(str(og.ns) + "parameterValue"))]
                tri = [(qname(ind), qname(URIRef(str(og.ns) + "hasAlgorithmParameter")), qname(p))]
                tri += [(qname(p), qname(URIRef(str(og.ns) + "parameterValue")), f'"{v}"') for v in vals]
                params.append({"name": _label(g, p), "level": "algorithm", "value": vals[0] if vals else None,
                               "triples": tri, "interpretive": False})
            for c in g.objects(ind, URIRef(str(og.ns) + "requiresParameterManipulation")):
                control.append({"name": _label(g, c), "triples": [(qname(ind), "a2:requiresParameterManipulation", qname(c))]})
        else:
            pof = URIRef(str(og.ns) + "algorithmParameterOf")
            for p in g.subjects(pof, ind):
                params.append({"name": _label(g, p), "level": "algorithm", "value": None,
                               "triples": [(qname(p), qname(pof), qname(ind))], "interpretive": False})
            fof = URIRef(str(og.ns) + "familyParameterOf")
            fams = _families(og, ind)
            for p, _, lit in g.triples((None, fof, None)):
                cls = FAMILY_CLASS.get(_norm(str(lit)))
                if cls and cls in fams:
                    params.append({"name": _label(g, p), "level": f"family ({cls.replace('_', ' ')})", "value": None,
                                   "triples": [(qname(p), qname(fof), f'"{lit}"')] + list(fams[cls]),
                                   "interpretive": True})
            fa = URIRef(str(og.ns) + "forAlgorithm")
            for pref in g.subjects(fa, ind):
                get = lambda n: next((str(v) for v in g.objects(pref, URIRef(str(og.ns) + n))), None)
                prefs.append({"name": _label(g, pref), "preferred": get("hasPreferredLevel"),
                              "justification": get("hasJustification"), "confidence": get("hasConfidenceLevel"),
                              "source": get("hasSource"), "triples": [(qname(pref), qname(fa), qname(ind))]})
    seen, uniq = set(), []
    for p in params:
        if (p["name"], p["level"]) not in seen:
            seen.add((p["name"], p["level"]))
            uniq.append(p)
    return {"ontology": key, "alg": alg, "in_catalogue": alg in featurebase(key).candidates,
            "parameters": uniq, "control": control, "preferences": prefs}


def guidance(alg: str) -> dict:
    """All three ontologies' parameter knowledge for one algorithm, plus a merged view."""
    per = {k: parameters_for(k, alg) for k in CONDITIONS}
    merged = {}
    for k, v in per.items():
        for p in v["parameters"]:
            m = merged.setdefault(_norm(p["name"]).replace("parameter", "").replace(alg.lower(), ""),
                                  {"name": p["name"], "values": {}, "named_by": [], "levels": set()})
            m["named_by"].append(k)
            m["levels"].add("algorithm" if p["level"] == "algorithm" else "family")
            if p["value"] is not None:
                m["values"][k] = p["value"]
    rows = []
    for m in merged.values():
        m["family_only"] = m.pop("levels") == {"family"}
        rows.append(m)
    rows.sort(key=lambda m: (m["family_only"], not m["values"], m["name"]))
    return {"alg": alg, "per_ontology": per, "merged": rows}


def coverage() -> dict:
    """How many catalogue algorithms get any parameter guidance, per ontology."""
    out = {}
    for k in CONDITIONS:
        cands = featurebase(k).candidates
        rows = [parameters_for(k, a) for a in cands]
        out[k] = {"catalogue": len(cands),
                  "with_algorithm_params": sum(1 for r in rows if any(p["level"] == "algorithm" for p in r["parameters"])),
                  "with_family_params": sum(1 for r in rows if any(p["level"] != "algorithm" for p in r["parameters"])),
                  "with_values": sum(1 for r in rows if any(p["value"] is not None for p in r["parameters"])),
                  "with_preferences": sum(1 for r in rows if r["preferences"]),
                  "with_control": sum(1 for r in rows if r["control"]),
                  "any": sum(1 for r in rows if r["parameters"] or r["preferences"] or r["control"])}
    # family literals that match no inspiration class (a modelling gap)
    g = load("manual").g
    lits = sorted({str(o) for s, p, o in g if frag(p) == "familyParameterOf"})
    out["unmatched_family_literals"] = [l for l in lits if _norm(l) not in FAMILY_CLASS]
    return out

"""Expert annotation form.

``make_form`` writes a short form that one expert can fill in (about 40 minutes): pooled
label judgments for a subset of the benchmark plus a few explanation ratings.
``analyse_form`` reads the returned CSV files, compares them with the provisional labels
and, with two or more annotators, computes Krippendorff's alpha. Nothing here produces
ratings.
"""

from __future__ import annotations

import csv
import json
import random

import numpy as np

from .explain import why
from .metrics import labels_for
from .problems import benchmark
from .recommend import recommend
from .shared_rules import PROGRAM
from .sources import CONDITIONS, PROJECT_ROOT, load_json

STUDY = PROJECT_ROOT / "study"
FORM = STUDY / "form"
LABELS = {a["id"]: a["label"] for a in load_json("algorithms.json")["algorithms"]}


def render_why(w: dict) -> str:
    if w.get("status") in ("excluded", "absent"):
        return "Not recommended: it fails a required condition."
    parts = []
    for c in w["contributions"]:
        r = PROGRAM.rule(c["rule"]) if any(x.id == c["rule"] for x in PROGRAM.rules) else None
        alg, rest = c["fact"].split(".", 1)
        feat, val = rest.split("=", 1)
        sign = "supports" if c["weight"] > 0 else "counts against"
        ev = "; ".join(" ".join(t) for t in c["triples"][:2]) or "no stated triple"
        ev = ev.replace("a2:", "kb:").replace("mh:", "kb:")        # namespaces would reveal the condition
        how = "inferred" if c["inferred"] else "stated"
        parts.append(f"- {r.text if r else c['rule']} The knowledge base {how} that it has {feat} = {val} "
                     f"(evidence: {ev}). This {sign} it ({c['weight']:+g}).")
    return "\n".join(parts) if parts else "- No rule distinguishes it; it is ranked on the base score only."


def make_form(n_per_family: int = 2, seed: int = 7, k: int = 5, n_explanations: int = 12):
    """A short form one expert can fill in about 40 minutes.

    Part A (labels): for a stratified sample of problems, judge the pooled items that any
    system actually shows (final top-k plus each ontology's top-3). Pooling is the standard
    way to judge only what matters for top-k metrics. Algorithms are shuffled and the
    provisional labels and recommending systems are hidden, to avoid anchoring.
    Part B (explanations, optional): rate a few final-pick explanations on two questions.
    """
    from .final import combine
    rng = random.Random(seed)
    P = list(benchmark())
    by_fam = {}
    for p in P:
        by_fam.setdefault(p.family, []).append(p)
    chosen = [q for fam in sorted(by_fam) for q in rng.sample(by_fam[fam], min(n_per_family, len(by_fam[fam])))]
    FORM.mkdir(parents=True, exist_ok=True)
    rows, hidden, expl = [], [], []
    for p in chosen:
        f = combine(p, k)
        pool = [i.alg for i in f.items[:k]]
        for o in CONDITIONS:
            pool += [s.alg for s in recommend("shared", o, p).ranking[:3]]
        pool = sorted(set(pool))
        rng.shuffle(pool)
        lab = labels_for(p)
        for a in pool:
            rows.append([p.id, p.name, a, LABELS[a], "", ""])
            hidden.append({"problem": p.id, "algorithm": a, "provisional": lab[a]})
        if f.pick:
            expl.append((p, f))
    rng.shuffle(expl)
    expl = expl[:n_explanations]
    with open(FORM / "A_labels.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["problem", "problem_name", "algorithm", "algorithm_name", "label(R/A/W/X)", "comment"])
        wr.writerows(rows)
    with open(FORM / "B_explanations.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["item", "problem", "recommended", "B1_reasons_are_correct_1to5", "B2_would_help_me_decide_1to5", "comment"])
        for i, (p, f) in enumerate(expl, 1):
            wr.writerow([f"E{i}", p.id, f.pick.alg, "", "", ""])
    with open(FORM / "explanations.md", "w", encoding="utf-8") as fh:
        fh.write("# Part B: explanations to rate\n\n")
        for i, (p, f) in enumerate(expl, 1):
            o = max(f.pick.support, key=f.pick.support.get)
            w = why("shared", o, p, f.pick.alg, k)
            fh.write(f"## E{i} ({p.id})\n\n**Problem.** {p.description}\n\n**Recommended:** {f.pick.alg} "
                     f"({LABELS[f.pick.alg]}), confidence {f.pick.confidence}.\n\n**Reasons.**\n{render_why(w)}\n\n")
    probs = "\n".join(f"- **{p.id}** {p.name}: {p.description}" for p in chosen)
    (FORM / "INSTRUCTIONS.md").write_text(FORM_TEXT.format(n_items=len(rows), n_probs=len(chosen),
                                                           n_expl=len(expl), problems=probs), encoding="utf-8")
    with open(STUDY / "form_answer_key.json", "w", encoding="utf-8") as fh:
        json.dump(hidden, fh, indent=1)
    return {"label_items": len(rows), "problems": len(chosen), "explanations": len(expl)}


FORM_TEXT = """# Short expert form (about 40 minutes)

Thank you for helping. Two parts; Part B is optional.

## Part A: is this algorithm a good choice for this problem? ({n_items} rows, {n_probs} problems)

Open `A_labels.csv`. For each row, write one letter in `label(R/A/W/X)`:

- **R** relevant: a first choice you would expect in the literature for this problem
- **A** acceptable: reasonable, would work
- **W** weak: possible, but a poor choice
- **X** inappropriate: would mislead a practitioner (for example a heuristic where a proven
  optimum is required, or a single-objective method for a many-objective problem)

Judge each algorithm on its own; the order is random and does not reflect any system.
Use `comment` for anything you are unsure about.

The problems:

{problems}

## Part B (optional): explanations ({n_expl} items)

Read `explanations.md`. For each item, rate in `B_explanations.csv` from 1 (strongly
disagree) to 5 (strongly agree):

- **B1** The reasons given are correct statements about the algorithm and the problem.
- **B2** These reasons would help me decide whether to use the algorithm.

Return the two CSV files. Please do not discuss the items with other annotators before
returning them.
"""


def analyse_form(returned) -> dict:
    """Agreement of returned labels with the provisional ones; with 2+ annotators also
    Krippendorff's alpha between them. Returns adjudicated labels for re-scoring."""
    from pathlib import Path
    order = {"X": 0, "W": 1, "A": 2, "R": 3}
    hidden = {(h["problem"], h["algorithm"]): h["provisional"]
              for h in json.load(open(STUDY / "form_answer_key.json", encoding="utf-8"))}
    files = sorted(Path(returned).glob("A_labels*.csv"))
    ann = {}
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            v = r["label(R/A/W/X)"].strip().upper()
            if v in order:
                ann.setdefault((r["problem"], r["algorithm"]), []).append(v)
    if not ann:
        return {"error": "no returned labels"}
    exact = [hidden[u] == vs[0] for u, vs in ann.items() for _ in [0]]
    within1 = [abs(order[hidden[u]] - order[vs[0]]) <= 1 for u, vs in ann.items()]
    out = {"annotators": len(files), "units": len(ann),
           "agreement_with_provisional_exact": float(np.mean(exact)),
           "agreement_with_provisional_within_one": float(np.mean(within1))}
    if len(files) > 1:
        units = sorted(ann)
        M = np.full((len(files), len(units)), np.nan)
        for j, u in enumerate(units):
            for i, v in enumerate(ann[u]):
                M[i, j] = order[v]
        out["alpha_ordinal_between_annotators"] = krippendorff_alpha(M)
    from collections import Counter
    out["adjudicated"] = {f"{u[0]}|{u[1]}": Counter(vs).most_common(1)[0][0] for u, vs in ann.items()}
    return out


def krippendorff_alpha(data: np.ndarray, level: str = "ordinal") -> float:
    """data: raters x units, np.nan for missing. Interval or ordinal metric."""
    data = np.asarray(data, float)
    vals = np.unique(data[~np.isnan(data)])
    if len(vals) < 2:
        return 1.0
    idx = {v: i for i, v in enumerate(vals)}
    c = np.zeros((len(vals), len(vals)))
    for u in data.T:
        u = u[~np.isnan(u)]
        m = len(u)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    c[idx[u[i]], idx[u[j]]] += 1.0 / (m - 1)
    n_v = c.sum(axis=1)
    n = n_v.sum()
    if level == "interval":
        d = (vals[:, None] - vals[None, :]) ** 2
    else:
        d = np.zeros_like(c)
        for a in range(len(vals)):
            for b in range(len(vals)):
                lo, hi = min(a, b), max(a, b)
                d[a, b] = (n_v[lo:hi + 1].sum() - (n_v[lo] + n_v[hi]) / 2) ** 2
    do = (c * d).sum()
    de = (np.outer(n_v, n_v) * d).sum() / (n - 1)
    return 1.0 - do / de if de else 1.0

"""Paired non-parametric statistics (problems are the unit of analysis)."""

from __future__ import annotations


import numpy as np
from scipy import stats as ss


def bootstrap_ci(x, n=10000, seed=0, alpha=0.05):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcoxon(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return {"W": 0.0, "p": 1.0, "n_nonzero": 0, "median_diff": 0.0, "r_rb": 0.0}
    res = ss.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    nz = d[d != 0]
    ranks = ss.rankdata(np.abs(nz))
    r_rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()   # matched-pairs rank-biserial
    return {"W": float(res.statistic), "p": float(res.pvalue), "n_nonzero": int(len(nz)),
            "median_diff": float(np.median(d)), "mean_diff": float(d.mean()), "r_rb": float(r_rb)}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def friedman(*cols):
    cols = [np.asarray(c, float) for c in cols]
    res = ss.friedmanchisquare(*cols)
    n, k = len(cols[0]), len(cols)
    w = res.statistic / (n * (k - 1))         # Kendall's W
    return {"chi2": float(res.statistic), "p": float(res.pvalue), "kendall_W": float(w)}


def signflip_interaction(d1, d2, n=20000, seed=0):
    """Paired permutation test that mean(d1 - d2) = 0, by random sign flips.
    d1, d2: per-problem rule effects (shared - native) for two ontologies."""
    diff = np.asarray(d1, float) - np.asarray(d2, float)
    obs = diff.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(diff)))
    null = (signs * diff).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n + 1)
    return {"mean_contrast": float(obs), "p": float(p)}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0


def cluster_test(a, b, clusters, n_boot=10000, seed=0):
    """Paired comparison that respects clustering (problems nested in families).

    Returns the mean difference, a cluster bootstrap 95% CI (resampling whole
    clusters), and an exact cluster-level sign-flip p-value: the per-cluster mean
    differences are flipped jointly over all 2^C sign patterns."""
    import itertools
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    labs = sorted(set(clusters))
    idx = {c: [i for i, x in enumerate(clusters) if x == c] for c in labs}
    cm = np.array([d[idx[c]].mean() for c in labs])
    w = np.array([len(idx[c]) for c in labs], float)
    obs = float((cm * w).sum() / w.sum())
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(labs), size=(n_boot, len(labs)))
    boots = (cm[pick] * w[pick]).sum(axis=1) / w[pick].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    if len(labs) <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(labs))))
        null = (signs * cm * w).sum(axis=1) / w.sum()
        p = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(20000, len(labs)))
        null = (signs * cm * w).sum(axis=1) / w.sum()
        p = float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / 20001)
    return {"mean_diff": obs, "ci95": [float(lo), float(hi)], "p_cluster": p,
            "clusters": len(labs), "min_p_possible": 2.0 / 2 ** len(labs)}

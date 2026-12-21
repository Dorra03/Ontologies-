"""Measure continuous objective landscapes before running a benchmark solver."""

from collections import defaultdict
from statistics import median

import numpy as np
from scipy.stats import qmc, rankdata


SEED = 1729
INSTANCE_IDS = (1, 2, 3, 4, 5)
POINTS_PER_DIMENSION = 10
FEATURE_DESCRIPTIONS = {
    "log2_dimension": "Base-two logarithm of the number of variables",
    "linear_rank_fit": "Share of objective-rank variation explained by a linear fit to sampled coordinates",
    "quadratic_rank_gain": "Additional rank variation explained by coordinate squares in the same fit",
    "nearby_rank_change": "Mean absolute change in normalized objective rank between nearby sample points",
    "lower_tail_share": "Share of the central objective range between the 10th and 50th percentiles",
}


def _explained_rank_variation(design, ranks):
    total = np.sum((ranks - ranks.mean()) ** 2)
    if total == 0:
        return 0.0
    weights = np.linalg.lstsq(design, ranks, rcond=None)[0]
    residual = np.sum((ranks - design @ weights) ** 2)
    return float(np.clip(1 - residual / total, 0, 1))


def probe_objective(objective, lower_bounds, upper_bounds):
    """Return descriptors and the number of objective calls on one bounded minimization problem."""
    lower, upper = np.asarray(lower_bounds, dtype=float), np.asarray(upper_bounds, dtype=float)
    if lower.ndim != 1 or lower.size == 0 or lower.shape != upper.shape:
        raise ValueError("Supply matching nonempty vectors of lower and upper bounds")
    width = upper - lower
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or not np.isfinite(width).all() or np.any(width <= 0):
        raise ValueError("Objective bounds must be finite and each lower bound must be smaller")
    dimension = lower.size
    anchors = POINTS_PER_DIMENSION * dimension // 2
    unit_points = 0.1 + 0.8 * qmc.LatinHypercube(d=dimension, seed=SEED).random(anchors)
    directions = np.random.default_rng(SEED + 1).normal(size=unit_points.shape)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    paired_points = unit_points + 0.1 * directions
    points = np.vstack((unit_points, paired_points))
    values = np.asarray([float(objective(lower + point * width)) for point in points])
    if not np.isfinite(values).all():
        raise ValueError("All objective evaluations must return finite values")
    ranks = (rankdata(values) - 1) / (len(values) - 1)
    design = np.column_stack((np.ones(len(points)), points))
    linear_fit = _explained_rank_variation(design, ranks)
    quadratic_fit = _explained_rank_variation(np.column_stack((design, points ** 2)), ranks)
    low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
    relative_tail = (middle - low) / (high - low) if high > low else 0.5
    return {
        "log2_dimension": float(np.log2(dimension)),
        "linear_rank_fit": linear_fit,
        "quadratic_rank_gain": max(0.0, quadratic_fit - linear_fit),
        "nearby_rank_change": float(np.mean(np.abs(ranks[:anchors] - ranks[anchors:]))),
        "lower_tail_share": float(relative_tail),
    }, len(values)


def probe_bbob(keys, dimensions):
    from cocoex import Suite

    options = f"dimensions: {','.join(map(str, dimensions))} instance_indices: 1-5"
    suite = Suite("bbob", "year: 2009", options)
    samples = defaultdict(dict)
    for problem in suite:
        key = (problem.id_function, problem.dimension)
        if key not in keys:
            continue
        features, cost = probe_objective(problem, problem.lower_bounds, problem.upper_bounds)
        if cost != problem.evaluations:
            raise ValueError(f"Unexpected probe cost on {problem.id}")
        if problem.id_instance in samples[key]:
            raise ValueError(f"Duplicate sampled instance {problem.id}")
        samples[key][problem.id_instance] = (features, cost)

    output = {}
    for key in keys:
        observed = samples[key]
        if tuple(sorted(observed)) != INSTANCE_IDS:
            raise ValueError(f"Missing probe instances for {key}")
        output[key] = {
            "features": {
                name: median(features[name] for features, _ in observed.values())
                for name in FEATURE_DESCRIPTIONS
            },
            "sample_evaluations": sum(cost for _, cost in observed.values()),
            "sample_evaluations_per_instance": POINTS_PER_DIMENSION * key[1],
            "sampled_instances": [
                {"instance": instance, "features": features, "objective_evaluations": cost}
                for instance, (features, cost) in sorted(observed.items())
            ],
        }
    return output

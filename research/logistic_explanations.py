"""Fit a binary logistic selector and verify exact feature contributions."""

import math

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


MODEL_SPEC = {"solver": "lbfgs", "penalty": "l2", "C": 1.0, "max_iter": 1000, "tol": 1e-9}


def fit_selector(features, labels, columns, classes):
    if set(labels) != set(classes):
        raise ValueError("Training requires observed winners from both solver variants")
    matrix = np.asarray([[row[column] for column in columns] for row in features], dtype=float)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    classifier = LogisticRegression(**MODEL_SPEC).fit(scaled, labels)
    if tuple(classifier.classes_) != tuple(classes) or classifier.n_iter_[0] >= MODEL_SPEC["max_iter"]:
        raise ValueError("Unexpected label order or unconverged logistic regression")
    params = {
        "columns": list(columns), "classes": list(classes),
        "intercept": float(classifier.intercept_[0]),
        "coefficients": classifier.coef_[0].tolist(),
        "centers": scaler.mean_.tolist(), "scales": scaler.scale_.tolist(),
        "training_rows": len(labels),
    }
    return params, scaler, classifier


def explain_prediction(params, features):
    """Replay a fitted logistic model and decompose its positive-class log odds."""
    cols, classes = params["columns"], params["classes"]
    if len(classes) != 2 or classes[0] >= classes[1] or not cols or len(set(cols)) != len(cols):
        raise ValueError("Unexpected selector artifact")
    parameters = (params["coefficients"], params["centers"], params["scales"])
    if any(len(values) != len(cols) for values in parameters):
        raise ValueError("Feature and coefficient counts disagree")
    intercept = params["intercept"]
    if not math.isfinite(intercept):
        raise ValueError("Model intercept must be finite")
    terms = []
    for name, weight, center, scale in zip(cols, *parameters, strict=True):
        value = features.get(name)
        if (
            type(value) not in (int, float) or not math.isfinite(value)
            or not all(math.isfinite(x) for x in (weight, center, scale)) or scale <= 0
        ):
            raise ValueError(f"Feature or model parameter is invalid for {name}")
        standardized = (value - center) / scale
        contribution = weight * standardized
        if not math.isfinite(contribution):
            raise ValueError(f"Feature contribution is outside model range for {name}")
        terms.append({
            "feature": name, "value": value, "training_mean": center,
            "standardized_value": standardized, "coefficient": weight,
            "log_odds_contribution": contribution,
        })
    log_odds = math.fsum([intercept, *(item["log_odds_contribution"] for item in terms)])
    terms.sort(key=lambda row: -abs(row["log_odds_contribution"]))
    strongest = terms[0]
    at_mean = log_odds - strongest["log_odds_contribution"]
    return {
        "selection": classes[int(log_odds > 0)], "positive_class": classes[1],
        "positive_class_probability": float(expit(log_odds)),
        "positive_class_log_odds": log_odds, "intercept": intercept,
        "feature_contributions": terms,
        "strongest_feature_at_training_mean": {
            "feature": strongest["feature"], "replacement_value": strongest["training_mean"],
            "positive_class_probability": float(expit(at_mean)),
            "selection": classes[int(at_mean > 0)],
        },
    }


def verify_explanation(params, features, scaler, classifier, explanation):
    matrix = [[features[name] for name in params["columns"]]]
    scaled = scaler.transform(matrix)
    log_odds = float(classifier.decision_function(scaled)[0])
    probability = float(classifier.predict_proba(scaled)[0, 1])
    if (
        not math.isclose(log_odds, explanation["positive_class_log_odds"], abs_tol=1e-10)
        or not math.isclose(probability, explanation["positive_class_probability"], abs_tol=1e-10)
        or classifier.predict(scaled)[0] != explanation["selection"]
    ):
        raise ValueError("Exported explanation does not reproduce the fitted classifier")

    perturbation = explanation["strongest_feature_at_training_mean"]
    changed = {**features, perturbation["feature"]: perturbation["replacement_value"]}
    new_matrix = [[changed[name] for name in params["columns"]]]
    new_probability = float(classifier.predict_proba(scaler.transform(new_matrix))[0, 1])
    if not math.isclose(new_probability, perturbation["positive_class_probability"], abs_tol=1e-10):
        raise ValueError("Feature replacement explanation does not reproduce the fitted classifier")

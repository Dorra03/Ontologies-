"""Train, evaluate and explain a learned selector for the archived GA and PSO variants."""

import argparse
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut

from .bbob_data import (
    DIMENSIONS, PRIMARY_TARGET, SNAPSHOT_SHA256, SOURCE, SUBMISSION_PAPERS, SUBMISSIONS, load_tables, performance,
)
from .landscape_features import FEATURE_DESCRIPTIONS, INSTANCE_IDS, POINTS_PER_DIMENSION, SEED, probe_bbob
from .learned_formulation import add_formulation_options, attach_formulation
from .logistic_explanations import MODEL_SPEC, explain_prediction, fit_selector, verify_explanation
from .files import read_json
from .ontology import COMPARISON, Ontology


FORMAT = "coefficient-explained-bbob-selector-v1"
CLASSES = tuple(sorted(SUBMISSIONS))
GRAPH_FIELDS = {
    "solution_requirement": ("approximate",),
    "search_preference": ("trajectory", "population"),
    "constraint_handling": ("repair", "penalty", "feasibility"),
}


def catalog_features(ontology):
    """Encode mapped facts and keep their RDF provenance separate from the learned score."""
    features, triples = {}, {}
    for candidate in ontology.candidates:
        if candidate["id"] not in SUBMISSIONS:
            continue
        for field, values in GRAPH_FIELDS.items():
            for value in values:
                name = f"{candidate['id']}_has_{value}_evidence"
                evidence = [item for item in candidate[field] if item["value"] == value]
                features[name] = int(bool(evidence))
                triples[name] = evidence
    return {"ontology": ontology.metadata, "features": features, "rdf_evidence": triples}


def _metrics(records, method):
    decisive = [row for row in records if row["lower_ert"] in CLASSES]
    correct = Counter()
    class_totals = Counter()
    by_function = defaultdict(list)
    errors, ratios = [], []
    reached = reachable = 0
    for row in records:
        prediction = row["predictions"][method]
        selection = prediction["selection"]
        finite = [value for value in row["normalized_ert"].values() if value is not None]
        selected_ert = row["normalized_ert"][selection]
        reachable += bool(finite)
        reached += selected_ert is not None
        if selected_ert is not None:
            ratios.append(selected_ert / min(finite))
        actual = row["lower_ert"]
        if actual in CLASSES:
            hit = actual == selection
            correct[actual] += hit
            class_totals[actual] += 1
            by_function[row["function"]].append(hit)
            errors.append((prediction["pso_probability"] - int(actual == "pso")) ** 2)
    total_correct = sum(correct.values())
    return {
        "correct_on_decisive": total_correct,
        "decisive_pairs": len(decisive),
        "accuracy": total_correct / len(decisive),
        "balanced_accuracy": mean(correct[key] / class_totals[key] for key in CLASSES),
        "mean_function_accuracy": mean(mean(hits) for hits in by_function.values()),
        "functions_with_decisive_pairs": len(by_function),
        "brier_score_on_decisive_pairs": mean(errors),
        "selected_variant_reached_target_in_archive": reached,
        "pairs_with_any_variant_reaching_target": reachable,
        "median_ert_ratio_when_selection_reached": median(ratios) if ratios else None,
        "selections": dict(Counter(row["predictions"][method]["selection"] for row in records)),
    }


def run_study(path):
    comparisons, results = performance(load_tables(path))
    records = [row for row in comparisons if row["target"] == PRIMARY_TARGET]
    probes = probe_bbob({(row["function"], row["dimension"]) for row in records}, DIMENSIONS)
    columns = tuple(FEATURE_DESCRIPTIONS)
    registry = {variant: catalog_features(Ontology(variant)) for variant in COMPARISON}
    designs = {"dimension_only": (columns[:1], {}), "landscape": (columns, {})}
    designs.update({
        f"landscape_{variant}": (columns + tuple(source["features"]), source["features"])
        for variant, source in registry.items()
    })

    functions = np.asarray([row["function"] for row in records])
    outcomes = np.asarray([row["lower_ert"] for row in records])
    features = [probes[(row["function"], row["dimension"])] for row in records]
    usable = np.isin(outcomes, CLASSES)
    design_rows = {
        name: [{**row["features"], **facts} for row in features]
        for name, (_, facts) in designs.items()
    }
    folds = {}
    checks = 0
    for training, testing in LeaveOneGroupOut().split(records, groups=functions):
        held_out = int(functions[testing[0]])
        training = training[usable[training]]
        if held_out in functions[training]:
            raise ValueError("A held-out benchmark function entered the training fold")
        counts = Counter(outcomes[training])
        majority = max(CLASSES, key=counts.__getitem__)
        folds[str(held_out)] = {
            "training_functions": sorted({int(functions[i]) for i in training}),
            "training_winner_counts": dict(counts),
            "models": {},
        }
        for i in testing:
            records[i].update(features[i])
            records[i]["predictions"] = {
                "training_majority": {"selection": majority, "pso_probability": counts["pso"] / len(training)}
            }
        for name, (design_columns, _) in designs.items():
            params, scaler, classifier = fit_selector(
                [design_rows[name][i] for i in training], outcomes[training], design_columns, CLASSES,
            )
            folds[str(held_out)]["models"][name] = params
            for i in testing:
                observations = design_rows[name][i]
                explanation = explain_prediction(params, observations)
                verify_explanation(params, observations, scaler, classifier, explanation)
                prediction = {
                    "selection": explanation["selection"], "pso_probability": explanation["positive_class_probability"],
                }
                if name == "landscape":
                    prediction["explanation"] = explanation
                records[i]["predictions"][name] = prediction
                checks += 1

    deployment = {
        name: fit_selector(
            [row for row, keep in zip(design_rows[name], usable, strict=True) if keep],
            outcomes[usable], design_columns, CLASSES,
        )[0]
        for name, (design_columns, _) in designs.items()
    }
    graph_effect = {
        variant: max(
            abs(row["predictions"][f"landscape_{variant}"]["pso_probability"]
                - row["predictions"]["landscape"]["pso_probability"])
            for row in records
        )
        for variant in registry
    }
    training_variation = {
        variant: sum(
            len({row[column] for row in design_rows[f"landscape_{variant}"]}) > 1
            for column in data["features"]
        )
        for variant, data in registry.items()
    }
    return {
        "format": FORMAT, "source": SOURCE, "source_sha256": SNAPSHOT_SHA256,
        "submissions": SUBMISSIONS, "submission_papers": SUBMISSION_PAPERS,
        "target": PRIMARY_TARGET, "source_outcome_counts": results[PRIMARY_TARGET],
        "training": {"model": "L2 logistic regression", "parameters": MODEL_SPEC,
                     "validation": "leave-one-function-out", "deployment_rows": int(usable.sum())},
        "probe_protocol": {"seed": SEED, "instances": INSTANCE_IDS,
                           "evaluations_per_dimension_per_instance": POINTS_PER_DIMENSION},
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("coco-experiment", "scikit-learn", "numpy", "scipy", "rdflib")
        }},
        "features": FEATURE_DESCRIPTIONS, "ontology_registry": registry,
        "varying_ontology_features": training_variation,
        "max_probability_change_from_adding_ontology_facts": graph_effect,
        "model_explanations_verified": checks,
        "metrics": {name: _metrics(records, name) for name in ("training_majority", *designs)},
        "deployment_models": deployment, "folds": folds, "held_out_predictions": records,
    }


def predict_report(path, model, feature_path=None, function=None, dimension=None):
    report = read_json(path)
    if report.get("format") != FORMAT or model not in report["deployment_models"]:
        raise ValueError("The report or model is not a learned BBOB selector")
    facts = report["ontology_registry"].get(model.removeprefix("landscape_"), {}).get("features", {})
    if feature_path is None:
        case = next((
            row for row in report["held_out_predictions"]
            if row["function"] == function and row["dimension"] == dimension
        ), None)
        if case is None:
            raise ValueError("Choose an evaluated BBOB function and dimension")
        features = case["features"]
        params = report["folds"][str(function)]["models"][model]
        context = {"scope": "held_out_function", "function": function, "dimension": dimension,
                   "probe_evaluations_per_instance": case["sample_evaluations_per_instance"]}
    else:
        features = read_json(feature_path)
        if not isinstance(features, dict):
            raise ValueError("Features must be a JSON object")
        params = report["deployment_models"][model]
        context = {"scope": "all_available_labeled_training"}
    return {
        **context, "model": model, "target": report["target"], "submissions": report["submissions"],
        **explain_prediction(params, {**features, **facts}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Train and evaluate on the pinned BBOB tables")
    evaluate.add_argument("tables", type=Path)
    evaluate.add_argument("--out", type=Path)
    predict = commands.add_parser("predict", help="Explain a held-out or new feature-vector prediction")
    predict.add_argument("report", type=Path)
    predict.add_argument("--model", default="landscape",
                         choices=("dimension_only", "landscape", *(f"landscape_{key}" for key in COMPARISON)))
    inputs = predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--features", type=Path)
    inputs.add_argument("--function", type=int)
    predict.add_argument("--dimension", type=int)
    add_formulation_options(predict)
    args = parser.parse_args()
    if args.command == "predict" and (args.function is None) != (args.dimension is None):
        parser.error("--function and --dimension must be used together")
    try:
        if args.command == "evaluate":
            report = run_study(args.tables)
        else:
            report = predict_report(args.report, args.model, args.features, args.function, args.dimension)
            report = attach_formulation(report, args.explain_with, args.device)
        output = json.dumps(report, allow_nan=False, indent=2) + "\n"
        if args.command == "evaluate" and args.out:
            args.out.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"learned-selector: {error}\n")


if __name__ == "__main__":
    main()

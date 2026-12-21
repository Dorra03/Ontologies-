"""Assess a learned GA/SA selector over job-shop sizes and evaluation budgets."""

import argparse
import json
import math
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut

from .jobshop_benchmark import (
    CHECKPOINTS, INSTANCE_SHA256, INSTANCE_SOURCE, METHODS, REFERENCE_SHA256, REFERENCE_SOURCE,
    SEEDS, load_instances, run_benchmark,
)
from .learned_formulation import add_formulation_options, attach_formulation
from .logistic_explanations import MODEL_SPEC, explain_prediction, fit_selector, verify_explanation
from .files import read_json


FORMAT = "coefficient-explained-jobshop-selector-v1"
CLASSES = tuple(sorted(METHODS))
FEATURES = {
    "log2_evaluations": "Base-two logarithm of the requested schedule-evaluation budget",
    "log2_jobs": "Base-two logarithm of the number of jobs",
    "log2_machines": "Base-two logarithm of the number of machines",
    "machine_load_cv": "Variation in total workloads across machines, relative to mean machine load",
    "duration_cv": "Variation in processing durations, relative to mean duration",
}


def problem_features(operations, budget):
    machines = len(operations[0])
    loads = [0] * machines
    durations = []
    for route in operations:
        for machine, duration in route:
            durations.append(duration)
            loads[machine] += duration
    return {
        "log2_evaluations": math.log2(budget), "log2_jobs": math.log2(len(operations)),
        "log2_machines": math.log2(machines), "machine_load_cv": pstdev(loads) / mean(loads),
        "duration_cv": pstdev(durations) / mean(durations),
    }


def _summary(rows, method):
    decisive = [row for row in rows if row["lower_makespan"] in CLASSES]
    correct = sum(row["predictions"][method]["selection"] == row["lower_makespan"] for row in decisive)
    gaps = [
        (row["median_makespan"][row["predictions"][method]["selection"]] / min(row["median_makespan"].values())) - 1
        for row in rows
    ]
    return {"correct": correct, "decisive": len(decisive),
            "accuracy": correct / len(decisive) if decisive else None,
            "mean_excess_makespan_against_two_solver_oracle": mean(gaps)}


def run_study(instance_path, reference_path):
    instances = load_instances(instance_path, reference_path)
    measurements = run_benchmark(instances)
    rows = []
    for case in measurements:
        for budget, medians in case["median_makespan"].items():
            winner = "tie" if medians["ga"] == medians["sa"] else min(medians, key=medians.get)
            rows.append({
                "instance": case["instance"], "size": f"{case['jobs']}x{case['machines']}",
                "budget": budget, "median_makespan": medians, "lower_makespan": winner,
                "features": problem_features(instances[case["instance"]][0], budget), "predictions": {},
            })
    groups = [row["size"] for row in rows]
    labels = np.asarray([row["lower_makespan"] for row in rows])
    columns_by_model = {"budget_only": ("log2_evaluations",), "jobshop_features": tuple(FEATURES)}
    folds = {}
    checks = 0
    for training, testing in LeaveOneGroupOut().split(rows, groups=groups):
        held_out = groups[testing[0]]
        training = [i for i in training if labels[i] in CLASSES]
        training_sizes = sorted({groups[i] for i in training})
        if held_out in training_sizes:
            raise ValueError("A held-out job-shop size entered training")
        folds[held_out] = {"training_sizes": training_sizes, "models": {}}
        for i in testing:
            budget = rows[i]["budget"]
            same_budget = Counter(labels[j] for j in training if rows[j]["budget"] == budget)
            if not same_budget:
                raise ValueError(f"No training observations at budget {budget}")
            rows[i]["predictions"]["training_majority_at_budget"] = {
                "selection": max(CLASSES, key=same_budget.__getitem__),
                "positive_class_probability": same_budget["sa"] / same_budget.total(),
            }
        for model, columns in columns_by_model.items():
            params, scaler, classifier = fit_selector(
                [rows[i]["features"] for i in training], labels[training], columns, CLASSES,
            )
            folds[held_out]["models"][model] = params
            for i in testing:
                prediction = explain_prediction(params, rows[i]["features"])
                verify_explanation(params, rows[i]["features"], scaler, classifier, prediction)
                rows[i]["predictions"][model] = prediction
                checks += 1
    return {
        "format": FORMAT, "instance_source": INSTANCE_SOURCE, "instance_sha256": INSTANCE_SHA256,
        "reference_source": REFERENCE_SOURCE, "reference_sha256": REFERENCE_SHA256,
        "methods": METHODS, "instances": len(instances), "seeds": SEEDS, "budgets": CHECKPOINTS,
        "training": {"model": "L2 logistic regression", "parameters": MODEL_SPEC,
                     "validation": "leave-one-job-machine-size-out"},
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("scikit-learn", "numpy", "scipy")
        }},
        "features": FEATURES, "model_explanations_verified": checks, "folds": folds,
        "metrics": {
            model: {
                "all": _summary(rows, model),
                "by_budget": {
                    budget: _summary([row for row in rows if row["budget"] == budget], model)
                    for budget in CHECKPOINTS
                },
            }
            for model in ("training_majority_at_budget", *columns_by_model)
        },
        "held_out_predictions": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Run the paired benchmark and grouped evaluation")
    evaluate.add_argument("instances", type=Path)
    evaluate.add_argument("references", type=Path)
    evaluate.add_argument("--out", type=Path)
    predict = commands.add_parser("predict", help="Replay a prediction for a held-out problem")
    predict.add_argument("report", type=Path)
    predict.add_argument("--instance", required=True)
    predict.add_argument("--budget", type=int, choices=CHECKPOINTS, required=True)
    predict.add_argument("--model", choices=("budget_only", "jobshop_features"), default="jobshop_features")
    add_formulation_options(predict)
    args = parser.parse_args()
    try:
        if args.command == "evaluate":
            report = run_study(args.instances, args.references)
        else:
            data = read_json(args.report)
            if data.get("format") != FORMAT:
                raise ValueError("Expected a learned job-shop selector report")
            row = next((
                item for item in data["held_out_predictions"]
                if item["instance"] == args.instance and item["budget"] == args.budget
            ), None)
            if row is None:
                raise ValueError("Choose a benchmark instance and an evaluated budget")
            params = data["folds"][row["size"]]["models"][args.model]
            report = {
                "scope": "held_out_job_machine_size", "model": args.model,
                "instance": args.instance, "budget": args.budget, "held_out_size": row["size"],
                **explain_prediction(params, row["features"]),
            }
            report = attach_formulation(report, args.explain_with, args.device)
        result = json.dumps(report, allow_nan=False, indent=2) + "\n"
        if args.command == "evaluate" and args.out:
            args.out.write_text(result, encoding="utf-8")
        else:
            print(result, end="")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"learned-jobshop: {error}\n")


if __name__ == "__main__":
    main()

"""Choose which ontology recommendation to follow using benchmark-trained evidence."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import BNode, Literal, RDF, URIRef

from .files import ROOT, read_json, sha256
from .learned_formulation import add_formulation_options, attach_formulation
from .learned_jobshop import FORMAT as JOBSHOP_FORMAT
from .learned_selector import FORMAT as COCO_FORMAT
from .logistic_explanations import explain_prediction
from .ontology import COMPARISON, Ontology


QUERY_DIRECTORIES = {
    "manual": "sparql_approach1_first", "llm": "sparql_approach2_llm", "hybrid": "sparql_approach3_hybrid",
}
SOURCE_LABELS = {"manual": "corrected manual", "llm": "LLM-generated", "hybrid": "hybrid"}
PROBLEM = URIRef("urn:ontology-research:comparison-problem")


def run_queries(portfolio, *, hard_constraints):
    """Run the repository's ranked previews with the same measured portfolio."""
    results = {}
    for variant in COMPARISON:
        ontology = Ontology(variant)
        graph, namespace = ontology.graph, ontology.namespace
        candidates = {
            URIRef(row["iri"]): row["id"] for row in ontology.candidates if row["id"] in portfolio
        }
        if set(candidates.values()) != set(portfolio):
            raise ValueError(f"The crosswalk has no complete mapping for {variant}")
        if variant == "llm":
            graph.add((PROBLEM, RDF.type, namespace.ProblemCharacteristic))
            if hard_constraints:
                graph.add((PROBLEM, namespace.hasConstraintType, namespace.HardConstraint))
        else:
            graph.add((PROBLEM, RDF.type, namespace.problem))
            graph.add((PROBLEM, namespace.hasSolutionRequirement, Literal("approximate")))
            if hard_constraints:
                constraint = BNode()
                graph.add((PROBLEM, namespace.hasConstraint, constraint))
                graph.add((constraint, namespace.hasConstraintStrictness, namespace.hard_constraints))

        query_path = ROOT / QUERY_DIRECTORIES[variant] / "recommender_ranked_preview.sparql"
        template = query_path.read_text(encoding="utf-8-sig")
        anchor = "WHERE {"
        if template.count(anchor) != 1:
            raise ValueError(f"Expected one WHERE anchor in {query_path.name}")
        values = " ".join(entity.n3() for entity in candidates)
        query = template.replace(anchor, f"{anchor}\n  VALUES ?algorithm {{ {values} }}", 1)
        query_rows = defaultdict(set)
        for row in graph.query(query, initBindings={"problem": PROBLEM}):
            query_rows[candidates[row.algorithm]].add((
                int(row.score), str(row.matchedSearchBehavior) == "yes", str(row.matchedMemoryFit) == "yes",
            ))
        # Multiple type or property paths can yield multiple rows per solver.
        maxima = {method: max(score for score, _, _ in values) for method, values in query_rows.items()}
        top_score = max(maxima.values(), default=None)
        results[variant] = {
            "ontology": ontology.metadata,
            "query": query_path.relative_to(ROOT).as_posix(), "query_sha256": sha256(query_path),
            "scores": dict(sorted(maxima.items())),
            "top_tier": sorted(method for method, score in maxima.items() if score == top_score),
            "query_trace": {
                method: [
                    {"score": score, "matched_search_behavior": search, "matched_memory_fit": memory}
                    for score, search, memory in sorted(rows)
                ]
                for method, rows in sorted(query_rows.items())
            },
        }
    return results


def decide(prediction, recommendations):
    """Identify which sources support the model's preferred measured solver."""
    method = prediction["selection"]
    sources = [variant for variant in COMPARISON if method in recommendations[variant]["top_tier"]]
    if not sources:
        status = "abstain"
        reason = f"The model favors {method.upper()}, and every ontology first tier omits that solver."
    elif len(sources) == 1:
        status = "follow_one"
        label = SOURCE_LABELS[sources[0]]
        reason = f"The {label} ontology alone puts the model's preferred solver, {method.upper()}, in its first tier."
    else:
        status = "shared_recommendation"
        labels = ", ".join(SOURCE_LABELS[variant] for variant in sources)
        reason = f"The first tiers of these ontology sources support {method.upper()} ({labels})."
    return {
        "status": status, "ontologies_to_follow": sources,
        "solver_to_follow": method if sources else None, "reason": reason,
    }


def _setup(report):
    if report.get("format") == COCO_FORMAT:
        return {"benchmark": "COCO BBOB", "portfolio": ("ga", "pso"), "hard_constraints": False,
                "model": "landscape", "target": report["target"]}
    if report.get("format") == JOBSHOP_FORMAT:
        return {"benchmark": "OR-Library job shop", "portfolio": ("ga", "sa"), "hard_constraints": True,
                "model": "budget_only"}
    raise ValueError("Expected a learned selector report from COCO or OR-Library")


def _row_prediction(report, row, model):
    group = str(row["function"]) if "function" in row else row["size"]
    params = report["folds"][group]["models"][model]
    return explain_prediction(params, row["features"])


def evaluate(report, config, recommendations):
    rows, statuses, results = [], Counter(), Counter()
    fixed_source_matches = dict.fromkeys(COMPARISON, 0)
    for row in report["held_out_predictions"]:
        prediction = _row_prediction(report, row, config["model"])
        decision = decide(prediction, recommendations)
        observed = row.get("lower_ert", row.get("lower_makespan"))
        decisive = observed in config["portfolio"]
        statuses[decision["status"]] += 1
        if decisive:
            results["decisive_pairs"] += 1
            results["model_correct_without_ontology_gate"] += prediction["selection"] == observed
            results["followed_decisive_pairs"] += decision["solver_to_follow"] is not None
            results["correct_followed_decisive_pairs"] += decision["solver_to_follow"] == observed
            for variant, response in recommendations.items():
                fixed_source_matches[variant] += observed in response["top_tier"]
        keys = ("function", "dimension") if "function" in row else ("instance", "size", "budget")
        rows.append({
            **{key: row[key] for key in keys},
            "model_prediction": prediction["selection"], "known_benchmark_winner": observed,
            **decision,
        })
    return {
        **config,
        "ontology_outputs": recommendations,
        "cases": len(rows), "status_counts": dict(statuses),
        "metrics": {**results, "fixed_source_winner_in_top_tier": fixed_source_matches},
        "evaluations": rows,
    }


def select(report, config, recommendations, *, function, dimension, instance, budget, checkpoint, device):
    if "target" in config:
        if function is None or dimension is None or instance is not None or budget is not None:
            raise ValueError("For COCO supply --function and --dimension")
        filters = {"function": function, "dimension": dimension}
    else:
        if instance is None or budget is None or function is not None or dimension is not None:
            raise ValueError("For OR-Library supply --instance and --budget")
        filters = {"instance": instance, "budget": budget}
    row = next(
        (row for row in report["held_out_predictions"] if all(row[key] == value for key, value in filters.items())),
        None,
    )
    if row is None:
        raise ValueError("Choose an evaluated benchmark problem")
    prediction = _row_prediction(report, row, config["model"])
    return {
        **config, **filters, "ontology_outputs": recommendations, **decide(prediction, recommendations),
        "explanation": attach_formulation(prediction, checkpoint, device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    assessment = commands.add_parser("evaluate", help="Measure ontology choices on held-out benchmark cases")
    assessment.add_argument("report", type=Path)
    assessment.add_argument("--out", type=Path)
    example = commands.add_parser("select", help="Explain which ontology to follow on one benchmark case")
    example.add_argument("report", type=Path)
    example.add_argument("--function", type=int)
    example.add_argument("--dimension", type=int)
    example.add_argument("--instance")
    example.add_argument("--budget", type=int)
    add_formulation_options(example)
    args = parser.parse_args()
    try:
        report = read_json(args.report)
        config = _setup(report)
        recommendations = run_queries(config["portfolio"], hard_constraints=config["hard_constraints"])
        if args.command == "evaluate":
            result = evaluate(report, config, recommendations)
        else:
            result = select(
                report, config, recommendations, function=args.function, dimension=args.dimension,
                instance=args.instance, budget=args.budget, checkpoint=args.explain_with, device=args.device,
            )
        result["benchmark_report_sha256"] = sha256(args.report)
        output = json.dumps(result, allow_nan=False, indent=2) + "\n"
        if args.command == "evaluate" and args.out:
            args.out.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"ontology-choice: {error}\n")


if __name__ == "__main__":
    main()

"""Check feature measurement and faithful replay of a fitted selector."""

import importlib.util
import json
import math
import unittest
from copy import deepcopy

from .learned_formulation import attach_formulation, formulate_prediction


class FormulationTests(unittest.TestCase):
    def setUp(self):
        self.prediction = {
            "selection": "ga",
            "positive_class": "sa",
            "positive_class_probability": 0.344,
            "feature_contributions": [{"feature": "log2_evaluations", "log_odds_contribution": -2.054}],
            "strongest_feature_at_training_mean": {"selection": "sa", "positive_class_probability": 0.804},
        }

    def test_valid_wording_changes_only_presentation(self):
        class LocalStub:
            metadata = {"checkpoint": "test"}

            def generate(self, _, payload, schema):
                return json.dumps({
                    name: sentences[-1] for name, sentences in payload["wording_options"].items()
                    if name in schema["required"]
                })

        before = deepcopy(self.prediction)
        result = formulate_prediction(self.prediction, LocalStub())
        self.assertEqual(result["renderer"], "local_llm_verified_wording")
        self.assertIn("favors GA", result["text"])
        self.assertIn("80.4%", result["text"])
        self.assertEqual(self.prediction, before)
        self.assertIs(attach_formulation(self.prediction, None, "cpu"), self.prediction)

    def test_invalid_or_duplicated_model_claims_use_verified_fallback(self):
        class InvalidStub:
            metadata = {"checkpoint": "test"}

            def generate(self, _, payload, schema):
                return self.answer

        stub = InvalidStub()
        for raw in (
            '{"decision":"Simulated annealing will win every time."}',
            '{"decision":"A","decision":"B"}',
            "Unstructured model output",
        ):
            with self.subTest(raw=raw):
                stub.answer = raw
                result = formulate_prediction(self.prediction, stub)
                self.assertEqual(result["renderer"], "verified_fallback")
                self.assertIn("selects GA", result["text"])
                self.assertNotIn("every time", result["text"])


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "sklearn")),
    "Install the optional selector dependencies",
)
class LearnedSelectorTests(unittest.TestCase):
    def test_learned_weights_explain_a_prediction_and_change_with_training_labels(self):
        from research.logistic_explanations import explain_prediction, fit_selector, verify_explanation

        rows = [{"variation": value, "constant": 1} for value in (0, 1, 2, 3, 4, 5)]
        labels = ["ga"] * 3 + ["pso"] * 3
        columns = tuple(rows[0])
        trained, scaler, classifier = fit_selector(rows, labels, columns, ("ga", "pso"))
        point = rows[-1]
        prediction = explain_prediction(trained, point)
        verify_explanation(trained, point, scaler, classifier, prediction)
        self.assertEqual(prediction["selection"], "pso")
        self.assertGreater(prediction["positive_class_probability"], 0.5)
        self.assertEqual(trained["coefficients"][1], 0)
        replay = prediction["intercept"] + sum(
            term["log_odds_contribution"] for term in prediction["feature_contributions"]
        )
        self.assertTrue(math.isclose(replay, prediction["positive_class_log_odds"]))
        swapped, _, _ = fit_selector(rows, labels[::-1], columns, ("ga", "pso"))
        self.assertEqual(explain_prediction(swapped, point)["selection"], "ga")

    def test_probe_reproduces_features_and_counts_bounded_objective_calls(self):
        from research.landscape_features import probe_objective

        points = []

        def objective(point):
            points.append(tuple(point))
            self.assertTrue(all(-5 <= x <= 5 for x in point))
            return sum(x * x for x in point)

        first, cost = probe_objective(objective, [-5, -5], [5, 5])
        second, _ = probe_objective(objective, [-5, -5], [5, 5])
        self.assertEqual(first, second)
        self.assertEqual(cost, 20)
        self.assertEqual(points[:cost], points[cost:])
        self.assertTrue(all(math.isfinite(value) for value in first.values()))
        with self.assertRaisesRegex(ValueError, "lower bound"):
            probe_objective(objective, [5, 5], [5, 5])

    def test_all_ontologies_supply_the_same_feature_schema_with_provenance(self):
        from rdflib.util import from_n3
        from research.learned_selector import catalog_features
        from research.ontology import Ontology

        keys = None
        for variant in ("manual", "llm", "hybrid"):
            ontology = Ontology(variant)
            registry = catalog_features(ontology)
            observed_keys = set(registry["features"])
            if keys is None:
                keys = observed_keys
            self.assertEqual(observed_keys, keys)
            self.assertEqual(len(observed_keys), 12)
            self.assertEqual(registry["features"]["pso_has_population_evidence"], int(variant == "llm"))
            for facts in registry["rdf_evidence"].values():
                for fact in facts:
                    for triple in fact["triples"]:
                        self.assertIn(tuple(from_n3(term) for term in triple), ontology.graph)

    def test_bbob_distinguishes_wins_ties_and_unreached_targets(self):
        from decimal import Decimal
        from research.bbob_data import PRIMARY_TARGET, TARGETS, performance

        pairs = ((1, 2), (3, 3), (None, 4), (None, None))
        records = {
            (function, 2): {
                method: {target: Decimal(score) if score is not None else None for target in TARGETS}
                for method, score in zip(("ga", "pso"), scores, strict=True)
            }
            for function, scores in enumerate(pairs, start=1)
        }
        rows, counts = performance(records)
        self.assertEqual(counts[PRIMARY_TARGET], {"ga": 1, "tie": 1, "pso": 1, "neither_reached_target": 1})
        self.assertIsNone(rows[-1]["normalized_ert"]["ga"])

"""Check the final selection contract and actual ontology query outputs."""

import unittest

from .ontology_choice import decide, run_queries


class OntologyChoiceTests(unittest.TestCase):
    def test_unique_source_and_shared_source_decisions(self):
        recommendations = {
            "manual": {"top_tier": ["ga"]}, "llm": {"top_tier": ["pso"]}, "hybrid": {"top_tier": ["ga"]},
        }
        unique = decide({"selection": "pso"}, recommendations)
        self.assertEqual(unique["status"], "follow_one")
        self.assertEqual(unique["ontologies_to_follow"], ["llm"])
        shared = decide({"selection": "ga"}, recommendations)
        self.assertEqual(shared["status"], "shared_recommendation")
        self.assertEqual(shared["ontologies_to_follow"], ["manual", "hybrid"])

    def test_abstains_when_all_sources_exclude_model_choice(self):
        recommendations = {variant: {"top_tier": ["ga"]} for variant in ("manual", "llm", "hybrid")}
        result = decide({"selection": "sa"}, recommendations)
        self.assertEqual(result["status"], "abstain")
        self.assertEqual(result["ontologies_to_follow"], [])
        self.assertIsNone(result["solver_to_follow"])

    def test_repository_queries_preserve_expected_measured_top_tiers(self):
        coco = run_queries(("ga", "pso"), hard_constraints=False)
        self.assertEqual({key: item["top_tier"] for key, item in coco.items()},
                         {"manual": ["ga"], "llm": ["pso"], "hybrid": ["ga"]})
        jobshop = run_queries(("ga", "sa"), hard_constraints=True)
        self.assertTrue(all(item["top_tier"] == ["ga"] for item in jobshop.values()))

"""Regression checks for the benchmark scoring and schedule witnesses."""

import unittest

from .jobshop_benchmark import (
    CHECKPOINTS, annealing, decode, genetic, initial_population, run_trial, verify_schedule,
)


class BenchmarkTests(unittest.TestCase):
    def test_schedule_verifier_rejects_machine_overlap(self):
        operations = (((0, 2), (1, 1)), ((0, 3), (1, 1)))
        schedule = []
        makespan = decode(operations, (0, 1, 0, 1), schedule)
        self.assertEqual(makespan, 6)
        verify_schedule(operations, schedule, makespan)
        schedule[1] = (1, 0, 0, 1, 4)
        with self.assertRaisesRegex(ValueError, "overlap"):
            verify_schedule(operations, schedule, makespan)

    def test_trials_use_shared_initial_best_and_equal_budgets(self):
        operations = (((0, 2), (1, 1)), ((1, 3), (0, 1)))
        initial = initial_population(operations, 9)
        trials = [run_trial(operations, initial, 9, method) for method in (genetic, annealing)]
        self.assertEqual(trials[0]["initial_best"], trials[1]["initial_best"])
        for trial in trials:
            self.assertEqual(trial["evaluations"], CHECKPOINTS[-1])
            best = list(trial["makespan"].values())
            self.assertEqual(best, sorted(best, reverse=True))

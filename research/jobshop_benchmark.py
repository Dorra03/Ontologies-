"""Evaluate scheduling heuristics on a pinned OR-Library subset."""

import math
import random
import re
from collections import defaultdict
from statistics import median

from .files import read_json, sha256


INSTANCE_SOURCE = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt"
REFERENCE_SOURCE = "https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances.json"
INSTANCE_SHA256 = "7f36d103332f94cfdeb76358e40927a57cfa7a426ebeaabd4de666350c69f028"
REFERENCE_SHA256 = "4abd54035bc7762ec96b81527f49ca372031466911408d66ff12762fe7882c97"
INSTANCES = ("ft06", "ft10", "ft20", *(f"la{i:02d}" for start in range(1, 41, 5) for i in (start, start + 1)))
SEEDS = tuple(range(10))
CHECKPOINTS = (250, 500, 1000)
INITIAL_COUNT = 24
METHODS = {"ga": "Steady-state genetic algorithm", "sa": "Swap-based simulated annealing"}


def load_instances(instance_path, reference_path):
    if sha256(instance_path) != INSTANCE_SHA256 or sha256(reference_path) != REFERENCE_SHA256:
        raise ValueError("Expected the pinned OR-Library and JSPLIB snapshots")
    references = {row["name"]: row for row in read_json(reference_path)}
    chunks = re.split(
        r"(?m)^[ \t]*instance[ \t]+(\w+)[ \t]*$",
        instance_path.read_text(encoding="ascii"),
    )
    blocks = dict(zip(chunks[1::2], chunks[2::2], strict=True))
    instances = {}
    for name in INSTANCES:
        data = [
            list(map(int, line.split())) for line in blocks[name].splitlines()
            if re.fullmatch(r"\s*\d+(?:\s+\d+)*\s*", line)
        ]
        jobs, machines = data[0]
        reference = references[name]
        if (jobs, machines) != (reference["jobs"], reference["machines"]) or len(data) != jobs + 1:
            raise ValueError(f"Dimensions disagree for {name}")
        operations = []
        for row in data[1:]:
            machine_ids, durations = row[::2], row[1::2]
            if sorted(machine_ids) != list(range(machines)) or len(durations) != machines or min(durations) <= 0:
                raise ValueError(f"Invalid operations for {name}")
            operations.append(tuple(zip(machine_ids, durations, strict=True)))
        instances[name] = (tuple(operations), reference["optimum"])
    return instances


def decode(operations, sequence, schedule=None):
    """Append each operation at the first time allowed by the two current completion times."""
    next_operation = [0] * len(operations)
    ready_job = [0] * len(operations)
    ready_machine = [0] * len(operations[0])
    for job in sequence:
        index = next_operation[job]
        machine, duration = operations[job][index]
        start = max(ready_job[job], ready_machine[machine])
        end = start + duration
        ready_job[job] = ready_machine[machine] = end
        next_operation[job] += 1
        if schedule is not None:
            schedule.append((job, index, machine, start, end))
    return max(ready_job)


def verify_schedule(operations, schedule, makespan):
    expected = {(job, index) for job, row in enumerate(operations) for index in range(len(row))}
    by_operation = {}
    by_machine = defaultdict(list)
    for job, index, machine, start, end in schedule:
        key = (job, index)
        if key not in expected or key in by_operation:
            raise ValueError("Schedule contains an unexpected or repeated operation")
        if start < 0 or (machine, end - start) != operations[job][index]:
            raise ValueError("Schedule machine or duration disagrees with the instance")
        by_operation[key] = (start, end)
        by_machine[machine].append((start, end))
    if set(by_operation) != expected or makespan != max(end for _, end in by_operation.values()):
        raise ValueError("Schedule is incomplete or has an incorrect makespan")
    for job, row in enumerate(operations):
        for index in range(1, len(row)):
            if by_operation[job, index - 1][1] > by_operation[job, index][0]:
                raise ValueError("An operation starts before its predecessor finishes")
    for intervals in by_machine.values():
        ordered = sorted(intervals)
        if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
            raise ValueError("Two operations overlap on a machine")


def swap(sequence, rng):
    left, right = rng.sample(range(len(sequence)), 2)
    child = list(sequence)
    child[left], child[right] = child[right], child[left]
    return tuple(child)


def crossover(first, second, jobs, rng):
    chosen = set(rng.sample(range(jobs), rng.randrange(1, jobs)))
    remaining = (job for job in second if job not in chosen)
    return tuple(job if job in chosen else next(remaining) for job in first)


def initial_population(operations, seed):
    rng = random.Random(seed)
    sequence = [job for job, row in enumerate(operations) for _ in row]
    population = []
    for _ in range(INITIAL_COUNT):
        rng.shuffle(sequence)
        population.append((decode(operations, sequence), tuple(sequence)))
    return population


def genetic(operations, initial, rng):
    population = initial.copy()
    for _ in range(CHECKPOINTS[-1] - len(initial)):
        first = min(rng.sample(population, 3))[1]
        second = min(rng.sample(population, 3))[1]
        child = crossover(first, second, len(operations), rng)
        if rng.random() < 0.2:
            child = swap(child, rng)
        result = (decode(operations, child), child)
        worst = max(range(len(population)), key=population.__getitem__)
        if result[0] <= population[worst][0]:
            population[worst] = result
        yield result


def annealing(operations, initial, rng):
    score, current = min(initial)
    moves = CHECKPOINTS[-1] - len(initial)
    start_temperature = max(1.0, 0.05 * score)
    for step in range(moves):
        temperature = start_temperature * 0.01 ** (step / (moves - 1))
        child = swap(current, rng)
        child_score = decode(operations, child)
        difference = child_score - score
        if difference <= 0 or rng.random() < math.exp(-difference / temperature):
            score, current = child_score, child
        yield child_score, child


def run_trial(operations, initial, seed, method):
    best_score, best_sequence = min(initial)
    milestones = {}
    evaluations = len(initial)
    for evaluations, (score, sequence) in enumerate(
        method(operations, initial, random.Random(seed + 10_000)), start=evaluations + 1,
    ):
        if score < best_score:
            best_score, best_sequence = score, sequence
        if evaluations in CHECKPOINTS:
            milestones[evaluations] = best_score
    if evaluations != CHECKPOINTS[-1] or tuple(milestones) != CHECKPOINTS:
        raise ValueError("Solver did not complete the agreed evaluation budget")
    schedule = []
    decode(operations, best_sequence, schedule)
    verify_schedule(operations, schedule, best_score)
    return {
        "seed": seed, "evaluations": evaluations, "initial_best": min(initial)[0],
        "makespan": milestones, "best_sequence": best_sequence,
    }


def run_benchmark(instances):
    records = []
    for name, (operations, optimum) in instances.items():
        trials = {method: [] for method in METHODS}
        for seed in SEEDS:
            initial = initial_population(operations, seed)
            for method, solver in (("ga", genetic), ("sa", annealing)):
                result = run_trial(operations, initial, seed, solver)
                if result["makespan"][CHECKPOINTS[-1]] < optimum:
                    raise ValueError(f"Reported optimum contradicted for {name}")
                trials[method].append(result)
        median_makespan = {
            budget: {
                method: median(trial["makespan"][budget] for trial in runs)
                for method, runs in trials.items()
            }
            for budget in CHECKPOINTS
        }
        records.append({
            "instance": name, "jobs": len(operations), "machines": len(operations[0]),
            "reference_optimum": optimum, "trials": trials, "median_makespan": median_makespan,
            "median_gap_percent": {
                method: 100 * (value - optimum) / optimum
                for method, value in median_makespan[CHECKPOINTS[-1]].items()
            },
        })
    return records

"""The frozen shared rule set: one rule program applied unchanged to every ontology.

Written after data/benchmark.json and data/reference_labels.json were hash-frozen
(data/FREEZE.md) and before any experiment was run. Each rule cites the textbook or
survey statement it encodes. Weights: representation match 2, objective-handling
match 3 (a single-objective method cannot return a Pareto set), everything else 1.
"""

from __future__ import annotations

from .rules import Program, Rule

TALBI = "Talbi 2009, Metaheuristics: From Design to Implementation, Wiley"
BLUM = "Blum & Roli 2003, ACM Computing Surveys 35(3):268-308"
ROTH = "Rothlauf 2006, Representations for Genetic and Evolutionary Algorithms, Springer"
DEB = "Deb 2001, Multi-Objective Optimization using Evolutionary Algorithms, Wiley"
COELLO = "Coello Coello 2002, CMAME 191(11-12):1245-1287"
MEZURA = "Mezura-Montes & Coello Coello 2011, Swarm and Evolutionary Computation 1(4):173-194"
JIN = "Jin & Branke 2005, IEEE TEVC 9(3):303-317"
GLOVER = "Glover & Laguna 1997, Tabu Search, Kluwer"
HYB = "Blum, Puchinger, Raidl & Roli 2011, Applied Soft Computing 11(6):4135-4151"
EIBEN = "Eiben, Hinterding & Michalewicz 1999, IEEE TEVC 3(2):124-141"

NOT_TIGHT = ("moderate", "generous")
RUGGED = ("multimodal", "rugged", "deceptive")
DISCRETE = ("permutation", "binary", "integer")

RULES = (
    # gates
    Rule("sh.gate_exact", "gate", "kind", ("exact",), when=(("solution", ("exact",)),), source=TALBI,
         text="A proven optimum requires an exact method."),
    Rule("sh.gate_approx", "gate", "kind", ("approximate",), when=(("solution", ("approximate",)),), source=TALBI,
         text="When an approximation is acceptable, candidates are approximate methods."),
    # representation
    Rule("sh.rep_cont", "score", "variables", ("continuous",), 2.0, (("variables", ("continuous",)),), ROTH,
         "Continuous decision variables favour methods designed for real-valued search spaces."),
    Rule("sh.rep_disc", "score", "variables", ("discrete",), 2.0, (("variables", DISCRETE),), ROTH,
         "Permutation, binary or integer variables favour methods designed for discrete search spaces."),
    Rule("sh.rep_mixed_c", "score", "variables", ("continuous",), 1.0, (("variables", ("mixed",)),), ROTH,
         "Mixed variables: partial credit for continuous capability."),
    Rule("sh.rep_mixed_d", "score", "variables", ("discrete",), 1.0, (("variables", ("mixed",)),), ROTH,
         "Mixed variables: partial credit for discrete capability."),
    # objectives
    Rule("sh.mo", "score", "multiobjective", (True,), 3.0, (("objective", ("multi",)),), DEB,
         "Several conflicting objectives call for a method that returns a Pareto-set approximation."),
    Rule("sh.so_mo", "score", "multiobjective", (True,), -2.0, (("objective", ("single",)),), DEB,
         "Pareto-based selection spends effort on diversity that a single objective does not need."),
    # time pressure and landscape (intensification vs diversification)
    Rule("sh.time_traj", "score", "search", ("trajectory",), 1.0, (("time_pressed", (True,)),), BLUM,
         "Under tight time, trajectory methods reach good local optima with fewer evaluations."),
    Rule("sh.time_fast", "score", "convergence", ("fast",), 1.0, (("time_pressed", (True,)),), BLUM,
         "Under tight time, fast-converging methods are preferred."),
    Rule("sh.explore_pop", "score", "search", ("population",), 1.0,
         (("landscape", RUGGED), ("time_budget", NOT_TIGHT), ("real_time", (False,))), BLUM,
         "A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification."),
    Rule("sh.explore_high", "score", "exploration", ("high",), 1.0,
         (("landscape", RUGGED), ("time_budget", NOT_TIGHT), ("real_time", (False,))), BLUM,
         "The same condition favours strongly exploring methods."),
    Rule("sh.unimodal_traj", "score", "search", ("trajectory",), 1.0, (("landscape", ("unimodal",)),), BLUM,
         "A unimodal landscape is solved efficiently by intensification alone."),
    # constraints
    Rule("sh.hard_ch", "score", "constraint_handling", ("repair", "feasibility"), 1.0,
         (("constraints", ("hard",)),), MEZURA,
         "Hard constraints favour repair operators or feasibility rules over penalties alone."),
    Rule("sh.soft_ch", "score", "constraint_handling", ("penalty",), 1.0, (("constraints", ("soft",)),), COELLO,
         "Soft constraints are naturally handled by penalty functions."),
    # dynamic and noisy problems
    Rule("sh.dyn_pop", "score", "search", ("population",), 1.0, (("dynamicity", ("dynamic",)),), JIN,
         "Changing optima favour populations that keep diversity."),
    Rule("sh.dyn_mem", "score", "adaptive_memory", (True,), 1.0, (("dynamicity", ("dynamic",)),), JIN,
         "Memory of past good solutions helps when the environment changes."),
    Rule("sh.noise_pop", "score", "search", ("population",), 1.0, (("uncertainty", ("stochastic",)),), JIN,
         "Populations implicitly average out noisy evaluations."),
    # combinatorial landscapes
    Rule("sh.comb_mem", "score", "adaptive_memory", (True,), 1.0,
         (("variables", DISCRETE), ("landscape", RUGGED)), GLOVER,
         "Adaptive memory (e.g. tabu lists) prevents cycling on rugged combinatorial landscapes."),
    Rule("sh.comb_hybrid", "score", "hybrid", (True,), 1.0,
         (("variables", DISCRETE), ("landscape", RUGGED), ("time_budget", NOT_TIGHT)), HYB,
         "Hybrids that pair global search with local search are the strongest on hard combinatorial problems."),
    # budget and scale
    Rule("sh.expensive_fast", "score", "convergence", ("fast",), 1.0, (("eval_cost", ("expensive",)),), TALBI,
         "Expensive evaluations favour methods that converge in few evaluations."),
    Rule("sh.large_lowmem", "score", "memory_footprint", ("low",), 1.0, (("scale", ("large",)),), TALBI,
         "Large instances favour methods with a small memory footprint."),
    Rule("sh.unknown_adapt", "score", "adaptive_parameters", (True,), 1.0, (("landscape", ("unknown",)),), EIBEN,
         "An unknown landscape favours methods that adapt their own parameters."),
)

PROGRAM = Program("shared", RULES, "Frozen shared rule set")

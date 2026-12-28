# Part B: explanations to rate

## E1 (F5)

**Problem.** Tune six hyperparameters (some integer, some real) of a deep model. One evaluation is a training run of 20 minutes with noisy validation accuracy, and only 50 evaluations are affordable.

**Recommended:** DE (Differential evolution), confidence medium.

**Reasons.**
- Mixed variables: partial credit for continuous capability. The knowledge base inferred that it has variables = continuous (evidence: kb:DE kb:suitableFor kb:ContinuousFunctionOptimization; kb:ContinuousFunctionOptimization kb:hasProblemDomain kb:Continuous). This supports it (+1).
- Under tight time, fast-converging methods are preferred. The knowledge base stated that it has convergence = fast (evidence: kb:DE kb:convergenceSpeed "fast"). This supports it (+1).
- Populations implicitly average out noisy evaluations. The knowledge base stated that it has search = population (evidence: kb:DE kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- Expensive evaluations favour methods that converge in few evaluations. The knowledge base stated that it has convergence = fast (evidence: kb:DE kb:convergenceSpeed "fast"). This supports it (+1).
- An unknown landscape favours methods that adapt their own parameters. The knowledge base stated that it has adaptive_parameters = True (evidence: kb:DE kb:requiresParameterManipulation kb:AdaptiveParameterControl). This supports it (+1).

## E2 (R6)

**Problem.** Vehicles pick up and deliver goods whose quantities are only known as distributions. Each plan is evaluated by a slow Monte Carlo simulation of recourse costs. Capacity and pairing constraints are strict.

**Recommended:** GA_PSO (GA + PSO), confidence high.

**Reasons.**
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base stated that it has search = population (evidence: kb:GA_PSO_Hybrid kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- The same condition favours strongly exploring methods. The knowledge base stated that it has exploration = high (evidence: kb:GA_PSO_Hybrid kb:explorationCapability "0.8"). This supports it (+1).
- Populations implicitly average out noisy evaluations. The knowledge base stated that it has search = population (evidence: kb:GA_PSO_Hybrid kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- Hybrids that pair global search with local search are the strongest on hard combinatorial problems. The knowledge base stated that it has hybrid = True (evidence: kb:GA_PSO_Hybrid rdf:type kb:HybridMetaheuristic). This supports it (+1).
- Expensive evaluations favour methods that converge in few evaluations. The knowledge base stated that it has convergence = fast (evidence: kb:GA_PSO_Hybrid kb:convergenceSpeed "fast"). This supports it (+1).

## E3 (D1)

**Problem.** Track the highest of several peaks in a ten-dimensional continuous landscape whose peaks move and change height every few thousand evaluations.

**Recommended:** CS (Cuckoo search), confidence medium.

**Reasons.**
- Continuous decision variables favour methods designed for real-valued search spaces. The knowledge base inferred that it has variables = continuous (evidence: kb:CS kb:suitableFor kb:ContinuousFunctionOptimization; kb:ContinuousFunctionOptimization kb:hasProblemDomain kb:Continuous). This supports it (+2).
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base stated that it has search = population (evidence: kb:CS kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- The same condition favours strongly exploring methods. The knowledge base stated that it has exploration = high (evidence: kb:CS kb:explorationCapability "0.85"). This supports it (+1).
- Changing optima favour populations that keep diversity. The knowledge base stated that it has search = population (evidence: kb:CS kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).

## E4 (R1)

**Problem.** Serve 100 customers from one depot with identical trucks. Truck capacity can never be exceeded. Minimise the total distance driven; near-optimal is acceptable.

**Recommended:** GA_PSO (GA + PSO), confidence medium.

**Reasons.**
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base inferred that it has search = population (evidence: kb:GA-PSO_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm rdf:type kb:population_based_search). This supports it (+1).
- Adaptive memory (e.g. tabu lists) prevents cycling on rugged combinatorial landscapes. The knowledge base inferred that it has adaptive_memory = True (evidence: kb:GA-PSO_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm kb:usesMemory "true"). This supports it (+1).
- Hybrids that pair global search with local search are the strongest on hard combinatorial problems. The knowledge base stated that it has hybrid = True (evidence: kb:GA-PSO_hybrid rdf:type kb:hybrid_MH). This supports it (+1).

## E5 (C2)

**Problem.** Choose which of 200 items to pack so that total value is maximised while total weight never exceeds the capacity. Each item is either taken or left. A good, not necessarily optimal, selection is enough.

**Recommended:** GA_PSO (GA + PSO), confidence medium.

**Reasons.**
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base inferred that it has search = population (evidence: kb:GA-PSO_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm rdf:type kb:population_based_search). This supports it (+1).
- Adaptive memory (e.g. tabu lists) prevents cycling on rugged combinatorial landscapes. The knowledge base inferred that it has adaptive_memory = True (evidence: kb:GA-PSO_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm kb:usesMemory "true"). This supports it (+1).
- Hybrids that pair global search with local search are the strongest on hard combinatorial problems. The knowledge base stated that it has hybrid = True (evidence: kb:GA-PSO_hybrid rdf:type kb:hybrid_MH). This supports it (+1).

## E6 (M2)

**Problem.** Sequence 50 jobs in a flow shop, trading off total completion time against total tardiness. The planner wants several Pareto-optimal sequences to choose from.

**Recommended:** MOEAD (MOEA/D), confidence high.

**Reasons.**
- Several conflicting objectives call for a method that returns a Pareto-set approximation. The knowledge base inferred that it has multiobjective = True (evidence: kb:MOEA/D rdf:type kb:decomposition_based_hybrid; kb:decomposition_based_hybrid rdfs:subClassOf kb:multi_objective_handling). This supports it (+3).
- Hybrids that pair global search with local search are the strongest on hard combinatorial problems. The knowledge base inferred that it has hybrid = True (evidence: kb:MOEA/D rdf:type kb:decomposition_based_hybrid; kb:decomposition_based_hybrid rdfs:subClassOf kb:multi_objective_handling). This supports it (+1).

## E7 (L5)

**Problem.** Optimise the 100000 weights of a control policy network directly from episode returns, which are noisy and require simulating an environment. Massive parallel hardware is available.

**Recommended:** CS (Cuckoo search), confidence medium.

**Reasons.**
- Continuous decision variables favour methods designed for real-valued search spaces. The knowledge base inferred that it has variables = continuous (evidence: kb:CS kb:suitableFor kb:ContinuousFunctionOptimization; kb:ContinuousFunctionOptimization kb:hasProblemDomain kb:Continuous). This supports it (+2).
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base stated that it has search = population (evidence: kb:CS kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- The same condition favours strongly exploring methods. The knowledge base stated that it has exploration = high (evidence: kb:CS kb:explorationCapability "0.85"). This supports it (+1).
- Populations implicitly average out noisy evaluations. The knowledge base stated that it has search = population (evidence: kb:CS kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- Large instances favour methods with a small memory footprint. The knowledge base stated that it has memory_footprint = low (evidence: kb:CS kb:memoryRequirement "low"). This supports it (+1).

## E8 (S6)

**Problem.** Schedule 120 project activities with precedence relations and renewable resources of limited capacity. Resource limits may never be exceeded. Minimise project duration.

**Recommended:** ACO (Ant colony optimization), confidence medium.

**Reasons.**
- Permutation, binary or integer variables favour methods designed for discrete search spaces. The knowledge base inferred that it has variables = discrete (evidence: kb:ACO kb:suitableFor kb:JobShopScheduling; kb:JobShopScheduling kb:hasProblemDomain kb:Combinatorial). This supports it (+2).
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base stated that it has search = population (evidence: kb:ACO kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- The same condition favours strongly exploring methods. The knowledge base stated that it has exploration = high (evidence: kb:ACO kb:explorationCapability "0.8"). This supports it (+1).
- Hard constraints favour repair operators or feasibility rules over penalties alone. The knowledge base stated that it has constraint_handling = feasibility (evidence: kb:ACO kb:supportsConstraintHandling kb:FeasibilityRule). This supports it (+1).

## E9 (K4)

**Problem.** Choose a cross-section from a catalogue for each of 25 truss members to minimise weight under stress and displacement limits. Each design check runs a structural analysis.

**Recommended:** GA_PSO (GA + PSO), confidence medium.

**Reasons.**
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base inferred that it has search = population (evidence: kb:GA-PSO_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm rdf:type kb:population_based_search). This supports it (+1).
- Adaptive memory (e.g. tabu lists) prevents cycling on rugged combinatorial landscapes. The knowledge base inferred that it has adaptive_memory = True (evidence: kb:GA-PSO_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm kb:usesMemory "true"). This supports it (+1).
- Hybrids that pair global search with local search are the strongest on hard combinatorial problems. The knowledge base stated that it has hybrid = True (evidence: kb:GA-PSO_hybrid rdf:type kb:hybrid_MH). This supports it (+1).

## E10 (L1)

**Problem.** Minimise a partially separable function of 1000 real variables with a budget of three million evaluations.

**Recommended:** CS (Cuckoo search), confidence medium.

**Reasons.**
- Continuous decision variables favour methods designed for real-valued search spaces. The knowledge base inferred that it has variables = continuous (evidence: kb:CS kb:suitableFor kb:ContinuousFunctionOptimization; kb:ContinuousFunctionOptimization kb:hasProblemDomain kb:Continuous). This supports it (+2).
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base stated that it has search = population (evidence: kb:CS kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- The same condition favours strongly exploring methods. The knowledge base stated that it has exploration = high (evidence: kb:CS kb:explorationCapability "0.85"). This supports it (+1).
- Large instances favour methods with a small memory footprint. The knowledge base stated that it has memory_footprint = low (evidence: kb:CS kb:memoryRequirement "low"). This supports it (+1).

## E11 (D3)

**Problem.** New delivery requests arrive during the day and must be inserted into running routes within seconds, without breaking capacity or time windows.

**Recommended:** GA_TS (GA + tabu search (memetic)), confidence medium.

**Reasons.**
- Under tight time, trajectory methods reach good local optima with fewer evaluations. The knowledge base inferred that it has search = trajectory (evidence: kb:GA-TS_hybrid kb:hasHybridComponent kb:tabu_search; kb:tabu_search rdf:type kb:advanced_local_search). This supports it (+1).
- Changing optima favour populations that keep diversity. The knowledge base inferred that it has search = population (evidence: kb:GA-TS_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm rdf:type kb:population_based_search). This supports it (+1).
- Memory of past good solutions helps when the environment changes. The knowledge base inferred that it has adaptive_memory = True (evidence: kb:GA-TS_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm kb:usesMemory "true"). This supports it (+1).
- Populations implicitly average out noisy evaluations. The knowledge base inferred that it has search = population (evidence: kb:GA-TS_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm rdf:type kb:population_based_search). This supports it (+1).
- Adaptive memory (e.g. tabu lists) prevents cycling on rugged combinatorial landscapes. The knowledge base inferred that it has adaptive_memory = True (evidence: kb:GA-TS_hybrid kb:hasHybridComponent kb:genetic_algorithm; kb:genetic_algorithm kb:usesMemory "true"). This supports it (+1).

## E12 (C3)

**Problem.** Assign one of k colours to each of 1000 vertices so that no two adjacent vertices share a colour, using as few colours as possible. Conflicts are not allowed in the final answer. The search space has many plateaus.

**Recommended:** ACO (Ant colony optimization), confidence medium.

**Reasons.**
- Permutation, binary or integer variables favour methods designed for discrete search spaces. The knowledge base inferred that it has variables = discrete (evidence: kb:ACO kb:suitableFor kb:JobShopScheduling; kb:JobShopScheduling kb:hasProblemDomain kb:Combinatorial). This supports it (+2).
- A multimodal, rugged or deceptive landscape with time to spare favours population-based diversification. The knowledge base stated that it has search = population (evidence: kb:ACO kb:hasSearchBehavior kb:PopulationBased). This supports it (+1).
- The same condition favours strongly exploring methods. The knowledge base stated that it has exploration = high (evidence: kb:ACO kb:explorationCapability "0.8"). This supports it (+1).
- Hard constraints favour repair operators or feasibility rules over penalties alone. The knowledge base stated that it has constraint_handling = feasibility (evidence: kb:ACO kb:supportsConstraintHandling kb:FeasibilityRule). This supports it (+1).


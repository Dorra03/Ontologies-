# Competency-question queries — Approach 3 (hybrid/fixed)

Ontology: `ontology_metaheuristics(3rd-Approach-Hybrid).ttl`
Namespace: `metaheuristicOntology:` = `http://www.semanticweb.org/asus/ontologies/2026/6/metaheuristicOntology#`

One file per competency question (CQ1–CQ9, with CQ4 split into 4a/4b), each a
single standalone, runnable SPARQL query. Every file's header comment explains
its own reasoning requirements and data gaps; the notes below are the
cross-cutting facts that apply across several files.

This ontology is a semantic repair of Approach 1: the same ~90 MH individuals
and the same inspiration/search-behavior direct-typing pattern are kept, but
the class hierarchy is repaired (`OptimizationEntity` / `OptimizationAlgorithm`
/ `OptimizationProblem` / `ProblemAspect` / `AlgorithmCriterion` roots,
declared pairwise disjoint) and the hybrid branch is substantially enriched.

## Modeling facts that shape these queries

- All 10 hybrid individuals (7 pairwise: ABC-HC_hybrid, ACO-GA_hybrid,
  GA-PSO_hybrid, GA-SA_hybrid, GA-TS_hybrid, PSO-SA_hybrid, PSO-TS_hybrid;
  plus NSGA-II, SPEA2, MOEA/D) are now typed `hybrid_MH` **directly** (no
  multi-hop subclass chain needed to recognise them as hybrids, unlike
  Approach 1), and their category is now expressed as a **property value**
  via `hasHybridizationType` instead of via `rdf:type` punning.
- A real component-listing property, `hasHybridComponent` (domain
  `hybrid_MH`, range `OptimizationAlgorithm`), **is** populated — but only
  for the 7 pairwise hybrids (e.g. `GA-PSO_hybrid` →
  `genetic_algorithm` + `praticle_swarm_optimization`). NSGA-II/SPEA2/MOEA-D
  have no components listed, even though they carry the richer category
  label — the two signals never co-occur on the same individual.
- `hasHybridizationType` values in use: `MH+MH` (all 7 pairwise hybrids,
  still just the coarse domain-mapping pun, now used as a value rather than
  a type), `pareto_based_hybrid` (NSGA-II, SPEA2), `decomposition_based_hybrid`
  (MOEA/D). **Update:** every one of the 10 now ALSO carries a proper
  `operational` value on the same property (the 7 pairwise hybrids get
  `structural` too), plus the finer breakdown underneath: for the 7 pairwise
  hybrids, `hasIntegrationStrategy` (pipeline/cycle/embedded/parallel),
  `hasCouplingLevel` (low/high-level) and `hasAlgorithmicDiversity` (all
  `heterogeneous_hybrids`, since each combines two different algorithm
  families) — see `cq2_hybridization_strategy.sparql` /
  `cq3_hybrid_category_from_components.sparql` for the full per-hybrid
  breakdown this now produces.
  **Deliberately NOT added:** `hasObjectiveHandlingStrategy` on
  NSGA-II/SPEA2/MOEA-D. Unlike Approach 1 (where this property's domain is
  `hybrid_MH`), in this ontology `hasObjectiveHandlingStrategy` has domain
  `problem` — a legitimate, different design choice (the *problem's*
  objective nature, not the algorithm's). Asserting it on an algorithm
  individual here forces that individual to also be typed `problem`, which
  is disjoint from `OptimizationAlgorithm`/`MH` and produces a real
  inconsistency (caught via a full OWL-RL disjoint-class scan — 228 pairs
  checked, 2 violations found and reverted; 0 violations in the final data).
  The multi-objective nature of these three is already conveyed by their
  pre-existing `pareto_based_hybrid`/`decomposition_based_hybrid` typing.
- Approach 1 was deliberately left untouched as the manually-engineered
  baseline for comparison — its `hasIntegrationStrategy` etc. keep their
  original self-referential-domain bug and its 10 hybrids keep their sparse,
  unpopulated taxonomy. Run `cq2`/`cq3` in both approaches' folders
  side-by-side to see the before/after contrast directly.
- `TSP_Instance1` is now typed `problem` directly (the Approach-1 bug where
  it was only typed the leaf class `optimization_problems`, causing a
  genuine OWL inconsistency, has been fixed) — CQ9's rule-emulation query
  returns results on the **raw graph already**, unlike Approach 1 where it
  needs RDFS closure first.
- `praticle_swarm_optimization` (PSO) still only carries `swarm_based`,
  missing `population_based_search` — this specific data bug was not in
  scope for the repair and persists unchanged from Approach 1.

## Recommendation layer (added to work toward the actual project goal:
## recommend an algorithm from a problem description + constraints)

- **`MH rdfs:subClassOf ApproximateAlgorithm`** was added as a new axiom.
  Without it, `recommendsAlgorithm`/`ApproximateAlgorithm`-keyed logic could
  only ever reach the 3 disconnected `_instance1` placeholder individuals
  (`GA_instance1`, `ACO_instance1`, `BranchAndBound_instance1`) — the real
  ~90-algorithm catalog (`genetic_algorithm`, `tabu_search`, etc.) was never
  linked to `ApproximateAlgorithm`/`ExactAlgorithm` at all. Verified this
  introduces 0 disjointness violations under full OWL-RL closure.
- **5 problem instances are now fully profiled** (`TSP_Instance1`,
  `PortfolioOptimization_Instance1`, `ProductionScheduling_Instance1`,
  `SmallExactAllocation_Instance1`, `RealTimeRobotPath_Instance1`), each with
  `hasDomain`, `hasGoal`, `hasDecisionVariable` (typed
  binary/continuous/integer), `hasConstraint` (with `hasConstraintStrictness`
  and, where relevant, `hasResourceType`), and `hasSolutionRequirement`.
  Previously there was exactly 1 instance with exactly 1 property populated.
- **New reification schema** for explainable recommendations:
  `AlgorithmRecommendation` class plus `forProblem`, `forAlgorithmCandidate`,
  `hasConfidenceScore`, `matchedCriterion` properties — mirroring the pattern
  this project's own analysis of Approach 2 recommended but never
  implemented anywhere.
- **`recommender_construct.sparql`**: a CONSTRUCT query that actually
  computes recommendations (something no SWRL rule in any of the 3
  approaches has ever done, since no SWRL reasoner runs in this toolchain).
  Heuristic: candidate pool by `hasSolutionRequirement`
  (approximate → the ~90 catalog, detected via inspiration-category OR
  search-behavior OR hybrid_MH typing, since neither of those branches is
  `subClassOf MH` any more post-repair, so a plain property path can't reach
  the catalog through the new `ApproximateAlgorithm` axiom without a real
  reasoner; exact → the placeholder), then +1 for search-behavior matching
  the problem's time-tightness (single-solution if `hasResourceType
  time_Constraint` present, else population-based) and +1 for `usesMemory`
  matching the problem's constraint strictness (memory-based under
  `hard_constraints`). Only the top-scoring tier per problem is materialized.
  Result on the 5 instances: the 2 problems with a dense constraint profile
  (`ProductionScheduling_Instance1`, `RealTimeRobotPath_Instance1`) narrow
  sharply to 2 candidates each (`tabu_search`, `ying_yang_pair_optimization`)
  and the exact-requirement problem narrows to the 1 real exact algorithm;
  the 2 loosely-constrained problems (`TSP_Instance1`,
  `PortfolioOptimization_Instance1`) still return 50+ tied candidates —
  expected, not a bug: 2 coarse criteria can't discriminate further among a
  catalog that's mostly population-based and memory-using, which is itself
  the honest lesson (richer constraints → sharper recommendations).
- **`recommender_ranked_preview.sparql`**: the same logic as a plain ranked
  `SELECT` for human inspection, since `CONSTRUCT` output is triples, not a
  table. Returns every candidate at every score tier (289 rows), not just the
  top tier `recommender_construct.sparql` materializes (112) -- that's the
  intended difference between the two files, not a bug.
  **Bug fixed:** this file originally lacked `DISTINCT`, so every row was
  silently duplicated once per extra `rdf:type` an algorithm carries (most
  have 2: one inspiration-category leaf, one search-behavior leaf) --
  `recommender_construct.sparql` already had `DISTINCT` in its inner
  subquery and was never affected.
- Verified via a full OWL-RL disjoint-class scan after every change in this
  section: 228 pairs checked, 0 violations in the final state.

## Further derived-inference queries

Three more CONSTRUCT queries, added to demonstrate deriving genuinely new
facts (not just recommendations) in areas this ontology doesn't state
directly:

- **`hybrid_shared_component_relations.sparql`** (hybrid domain): derives
  `relatedViaSharedComponent` between any two `hybrid_MH` individuals that
  combine the same base algorithm -- e.g. `GA-PSO_hybrid` and `GA-SA_hybrid`
  both use `genetic_algorithm`, so they're linked as related variants. 22
  triples produced (both directions asserted explicitly, not left to
  `owl:SymmetricProperty` inference). Only meaningful in this approach --
  Approach 1 has no `hasHybridComponent` data at all, and Approach 2 has zero
  `HybridMetaheuristic` individuals ever asserted, so the same query would
  return nothing in either.
- **`hybrid_component_popularity.sparql`** (hybrid domain): derives
  `hasHybridizationCount` on each base algorithm -- how many hybrids use it.
  Surfaces that `genetic_algorithm` is the most-hybridized base algorithm in
  this catalog (used by 4 of the 7 pairwise hybrids), `praticle_swarm_optimization`
  by 3, `simulated_annealing`/`tabu_search` by 2 each -- not stated anywhere
  as a single fact today, only computable by re-running a GROUP BY each time.
- **`classification_materialize_categories.sparql`** (algorithm
  classification): materializes the top-level inspiration-category and
  search-behavior-category `rdf:type` directly onto every algorithm
  individual (113 new triples), instead of leaving it reachable only via
  `a/rdfs:subClassOf*`. This is the single most-repeated theme across CQ1,
  CQ4, CQ6, CQ7, CQ8 in this project -- individuals are typed with leaf
  classes only, so e.g. `simulated_annealing a physical_law` isn't asserted
  anywhere, only derivable. Running this and merging its output back into the
  ontology is exactly what a reasoner's RDFS materialization step would do;
  afterward, plain single-hop queries work everywhere without a property path
  or reasoner attached. It does NOT fix non-reasoning gaps: `praticle_swarm_optimization`
  still won't gain `population_based_search`, since that's a missing
  assertion, not a missing inference (no axiom links `swarm_based` to
  `population_based_search`).

All three verified to parse and execute correctly (22 / 7 / 113 constructed
triples respectively) before being added to the notebook.

## ASK and DESCRIBE queries (same question, same shape, across all three approaches)

- **`ask_hybrid_components_known.sparql`** — "does this ontology know which
  base algorithms compose at least one hybrid?" Answer here: **true** (7 of
  10 hybrid individuals have `hasHybridComponent`). Approach 1 answers
  **false**; Approach 2 answers **true** too (3 hybrids).
- **`describe_example_hybrid.sparql`** — `DESCRIBE` the same real-world
  concept (a GA+PSO hybrid) in all three approaches. Here: **11 triples**
  (comment, `hasHybridComponent` x2, `hasHybridizationType` x3,
  `hasIntegrationStrategy`, `hasCouplingLevel`, `hasAlgorithmicDiversity`).
  Approach 1: 2 triples for the identical concept. Approach 2: 13 triples
  (slightly richer, since it also carries numeric capability facts this
  approach's hybrids don't).

Neither query required any further ontology changes.

# Competency-question queries — Approach 2 (LLM-generated)

Ontology: `metaheuristics_ontology(LLM-generated-2nd-Approch).ttl`
Namespace: `mh:` = `http://example.org/metaheuristics#`

One file per competency question (CQ1–CQ9, with CQ4 split into 4a/4b), each a
single standalone, runnable SPARQL query. Every file's header comment explains
its own reasoning requirements and data gaps; the notes below are the
cross-cutting facts that apply across several files.

## Modeling facts that shape these queries

- Clean upper/domain/task layering. Search behavior (`TrajectoryBased` /
  `PopulationBased`), solution type (`SingleSolutionBased` /
  `PopulationSolutionBased`) and inspiration type (Biologically / Physically /
  Chemically-Inspired) are all **directly asserted** as object-property
  values on every algorithm individual (`mh:hasSearchBehavior`,
  `mh:hasSolutionType`, `mh:hasInspirationType`) — unlike Approach 1/3, no
  subclass roll-up is needed to read these off.
- "Algorithm family" (e.g. `EvolutionaryAlgorithm`, `SwarmIntelligence`) is
  purely a class-hierarchy concept: an individual such as `mh:GA` is typed
  with the most specific class (`mh:GeneticAlgorithm`) and its family is a
  superclass reached via `rdfs:subClassOf*` — this half of CQ1 *does* need
  transitive-closure reasoning, even though the search-category half does
  not.
- `HybridMetaheuristic` has real subclasses (`MemoryAugmented`,
  `MultiObjective`) and a real property model (`hybridizationStrategy`,
  `combines`). **Update:** the ontology originally shipped with zero
  individuals ever asserted as `HybridMetaheuristic`, making CQ2/CQ3 return
  empty; 3 hybrid individuals were added to close that gap —
  `mh:GA_PSO_Hybrid` (`ParallelHybridization`, combines GA+PSO),
  `mh:GA_SA_Hybrid` (`IntegratedHybridization`, combines GA+SA), and
  `mh:GA_TS_Hybrid` (`SequentialHybridization`, combines GA+TS, typed the
  more specific `mh:MemoryAugmented` rather than the generic class directly —
  `GA_TS_Hybrid` is a memetic algorithm, i.e. a genetic algorithm whose
  offspring get a tabu-search refinement step each generation). CQ2/CQ3 now
  use `a/rdfs:subClassOf*` so `GA_TS_Hybrid` is still found even though it's
  only typed with the subclass, not `HybridMetaheuristic` directly — the same
  one-hop reasoning pattern CQ1 already needed for algorithm "family".
  `hasInspirationType` was deliberately left unset on `GA_SA_Hybrid` and
  `GA_TS_Hybrid` since their two parent algorithms don't share one inspiration
  category (this property is single-valued in practice throughout the file) —
  `GA_PSO_Hybrid` gets `BiologicallyInspired` since both parents share it.
- `mh:relatedAlgorithm` / `mh:specialization` are declared
  (`relatedAlgorithm` is even declared `owl:SymmetricProperty`) but never
  asserted on any individual — "similar search behavior" must be read off
  the shared `mh:hasSearchBehavior` value instead.
- The problem/task layer is rich: 5 problem individuals each carry 8
  characteristics (domain, application domain, objective type,
  dimensionality, landscape, constraint type, budget, real-time), plus 19
  SWRL rules and curated `mh:suitableFor` / `mh:recommendedFor` baseline
  facts.

## Ported recommender/derived-inference queries (for cross-approach comparison)

Five files adapted from `sparql_approach3_hybrid/` (same heuristic intent,
genuinely re-targeted to this schema, not find-replaced):

- **`recommender_construct.sparql`** / **`recommender_ranked_preview.sparql`**:
  `hasSolutionRequirement` is declared but **never asserted** on any of the 5
  problem instances here (a real, approach-specific data gap) — the
  approximate/exact split Approach 1/3 use isn't available, so the candidate
  pool is simply all 20 `MetaheuristicAlgorithm` individuals. Search-behavior
  is a **direct** property (`hasSearchBehavior`) here, no property path
  needed. `hasRealTimeRequirement`/`hasConstraintType` stand in for
  Approach 1/3's resource-constraint/hard-constraint signals.
  `memoryRequirement` is a 3-level string (low/medium/high) instead of a
  boolean — **caught and fixed a real bug** where its values carry an `@en`
  language tag, silently breaking a plain string comparison until `STR()`
  was added. Reuses this approach's OWN existing reification schema
  (`AlgorithmRecommendation`/`forProblem`/`confidenceScore`/
  `matchedCharacteristic`) instead of inventing new vocabulary, since it was
  already there (unlike Approach 1/3). **Result is sharper than Approach
  1/3 for the analogous problem**: `RobotControl` (real-time + hard
  constraint) narrows to exactly 1 candidate (`TS`) — the 3-level
  `memoryRequirement` discriminates better than a boolean.
- **`hybrid_shared_component_relations.sparql`** /
  **`hybrid_component_popularity.sparql`**: use `mh:combines` instead of
  `hasHybridComponent`. Unlike Approach 1 (empty — no component data at
  all), this DOES produce real results: `GA` is shared by all 3 hybrid
  individuals added earlier in this project (`GA_PSO_Hybrid`,
  `GA_SA_Hybrid`, `GA_TS_Hybrid`), giving 6 relations and a
  `hasHybridizationCount` of 3 for `GA`. Genuine 3-way comparison: 0 facts
  (Approach 1) vs. 4 facts among 3 hybrids (here) vs. 7 facts among 10
  hybrids (Approach 3).
- **`classification_materialize_categories.sparql`**: **retargeted, not
  ported** — this approach's inspiration/search-behavior axes are already
  direct properties (no rollup needed there at all), so the analogous
  "leaf-typed, needs a property path today" gap here is **algorithm
  family** instead: `mh:GA a mh:GeneticAlgorithm` is asserted, but
  `mh:GA a mh:EvolutionaryAlgorithm` / `PopulationBasedAlgorithm` /
  `MetaheuristicAlgorithm` are only reachable via `subClassOf*` — this
  materializes those (31 new triples).

Two new properties (`relatedViaSharedComponent`, `hasHybridizationCount`)
were added to support these, mirroring Approach 3's vocabulary exactly.
Verified via a full OWL-RL disjoint-class scan: 31 pairs checked, 0
violations.

## ASK and DESCRIBE queries (same question, same shape, across all three approaches)

- **`ask_hybrid_components_known.sparql`** — "does this ontology know which
  base algorithms compose at least one hybrid?" Answer here: **true** (the
  3 hybrid individuals added earlier in this project all have `mh:combines`
  asserted). Approach 1 answers **false**.
- **`describe_example_hybrid.sparql`** — `DESCRIBE` the same real-world
  concept (a GA+PSO hybrid) in all three approaches. Here: **13 triples**
  (label, comment, `combines`, `hybridizationStrategy`, `hasSearchBehavior`,
  `hasSolutionType`, `hasInspirationType`, plus 4 numeric capability facts)
  — the richest of the three. Approach 1: 2 triples. Approach 3: 11 triples.

Neither query required any further ontology changes.

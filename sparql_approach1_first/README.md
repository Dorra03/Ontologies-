# Competency-question queries — Approach 1

Ontology: `metaheuristic_ontology(1st-Approach).ttl`
Namespace: `metaheuristicOntology:` = `http://www.semanticweb.org/asus/ontologies/2026/6/metaheuristicOntology#`

One file per competency question (CQ1–CQ9, with CQ4 split into 4a/4b), each a
single standalone, runnable SPARQL query. Every file's header comment explains
its own reasoning requirements and data gaps; the notes below are the
cross-cutting facts that apply across several files.

## Modeling facts that shape these queries

- No separate "algorithm family" class exists. The 7 direct children of
  `inspirationSource` (`evolution_based`, `human_based`, `mathematics_based`,
  `miscellaneous`, `music_based`, `physical_law`, `swarm_based`) are used as
  "family" throughout.
- MH individuals are multi-typed directly via `rdf:type` against **leaf**
  classes (e.g. `Chemistry_based`, `advanced_local_search`) instead of via the
  dedicated object properties `hasInspirationSourceCategory` /
  `hasSearchBehavior`, which are declared in the schema but never asserted on
  any individual in this file.
- 10 individuals are transitively `hybrid_MH`: 7 pairwise hybrids
  (ABC-HC_hybrid, ACO-GA_hybrid, GA-PSO_hybrid, GA-SA_hybrid, GA-TS_hybrid,
  PSO-SA_hybrid, PSO-TS_hybrid) typed only via the coarse
  `problem_domain_mapping` pun classes (`MH+MH` / `MH+ML` /
  `MH+Mathematical_programming`), plus 3 multi-objective algorithms (NSGA-II,
  SPEA2 → `pareto_based_hybrid`; MOEA/D → `decomposition_based_hybrid`) that
  do carry a genuinely qualitative category. `hasHybridizationType`,
  `hasHybridCategory`, `hasCouplingLevel` and `hasAlgorithmicDiversity` are
  declared but **never populated** — every category above is expressed only
  via `rdf:type` punning. There is **no** `hasHybridComponent`-equivalent
  property anywhere, so component algorithms are not represented as data at
  all (only as substrings of the individual's local name, e.g.
  `"ACO-GA_hybrid"`, which is not queryable as semantics). Also note
  `hasIntegrationStrategy`, `hasCouplingLevel`, `hasAlgorithmicDiversity` and
  `hasObjectiveHandlingStrategy` have a self-referential `rdfs:domain` bug
  (domain = the value-class itself instead of `hybrid_MH`) in this file --
  left as-is here since Approach 1 is the manually-engineered baseline; the
  same bug is fixed and populated in Approach 3
  (`sparql_approach3_hybrid/README.md`), which is the better place to compare
  a fully populated hybrid taxonomy against this sparse original.
- Recognising the 7 pairwise hybrids as `hybrid_MH` requires a 3-hop
  `rdfs:subClassOf` chain (`MH+MH` → `problem_domain_mapping` → `operational`
  → `hybrid_MH`); recognising NSGA-II/SPEA2/MOEA-D requires a 4-hop chain. A
  single-hop `?x a metaheuristicOntology:hybrid_MH` pattern misses all 10.
- `praticle_swarm_optimization` (PSO, sic) is only typed `swarm_based` —
  missing the `population_based_search` type every other swarm-based
  algorithm carries. This is a data bug, not fixable by reasoning (no axiom
  links `swarm_based` to `population_based_search`).
- There is a known class-hierarchy defect (`algorithm ⊑ problem`,
  `domain_of_application ⊑ problem`, etc. — repaired in Approach 3) that
  causes RDFS closure to spuriously type algorithm individuals
  (`GA_instance1`, `ACO_instance1`, `BranchAndBound_instance1`) as `problem`
  individuals. This is visible if you run CQ5/CQ9 under RDFS reasoning and
  inspect all bindings of `?problem`.

## Ported recommender/derived-inference queries (for cross-approach comparison)

Five files ported VERBATIM in logic from `sparql_approach3_hybrid/` (same
files, same names), to compare identical heuristics against this approach's
untouched, sparser data:

- **`recommender_construct.sparql`** / **`recommender_ranked_preview.sparql`**:
  same 3-criterion heuristic as Approach 3. One adjustment was required:
  `?problem a metaheuristicOntology:problem` had to become
  `?problem a ?probLeaf . ?probLeaf rdfs:subClassOf* metaheuristicOntology:problem`
  because `TSP_Instance1` is only typed the leaf class `optimization_problems`
  here (the CQ9 bug, left unfixed as this is the untouched baseline).
  **The ontology file itself is 100% unmodified — 1,744 triples, identical
  to the original.** `AlgorithmRecommendation`/`forProblem`/
  `forAlgorithmCandidate`/`hasConfidenceScore`/`matchedCriterion` are used as
  the CONSTRUCT's output vocabulary but are **not declared anywhere in this
  ontology** (no `owl:Class`/`owl:ObjectProperty` triples for them exist
  here, unlike Approach 3, which does declare them). This has zero effect on
  the query: SPARQL doesn't require a predicate to be pre-declared to use it
  in a `CONSTRUCT` template, and results are verified identical (456/72
  rows) with or without the declarations. **Result: max achievable score is
  2, not 3** regardless — this approach's only problem instance has zero
  `hasConstraint` data, so the hard-constraint/memory-fit criterion can
  never contribute a point. That's the real comparison payoff: identical
  logic, sharply less discriminating result, purely because of how little
  the baseline problem is described.
- **`hybrid_shared_component_relations.sparql`** /
  **`hybrid_component_popularity.sparql`**: return **empty** here — this
  approach has no `hasHybridComponent` data at all (0 triples, verified).
  Compare directly against Approach 3's 22 relations / 7 popularity facts
  from the identical query shape.
- **`classification_materialize_categories.sparql`**: produces the **same
  113 triples** as Approach 3 — this specific reasoning gap (leaf-typed
  inspiration/search-behavior categories) is identical in both approaches,
  since the Approach-3 repair didn't touch this branch.

**The ontology file (`metaheuristic_ontology(1st-Approach).ttl`) itself
contains zero modifications of any kind** — no new classes, no new
properties, no changed axioms, no changed individuals. It remains exactly
as manually authored. Only the `.sparql` query files in this folder are new.

## ASK and DESCRIBE queries (same question, same shape, across all three approaches)

- **`ask_hybrid_components_known.sparql`** — "does this ontology know which
  base algorithms compose at least one hybrid?" Answer here: **false**
  (`hasHybridComponent` is declared but never asserted). Approach 2 and 3
  both answer **true**.
- **`describe_example_hybrid.sparql`** — `DESCRIBE` the same real-world
  concept (a GA+PSO hybrid) in all three approaches. Here: **2 triples**
  (bare `rdf:type` only). Approach 2: 13 triples. Approach 3: 11 triples.
  Same individual, same query, three very different amounts of actual
  knowledge about it — a clean illustration of this approach's sparse
  hybrid data versus the other two.

Neither query required or made any ontology change (pure reads).

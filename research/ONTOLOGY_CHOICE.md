# Choosing which ontology recommendation to follow

The final layer receives a benchmark problem and runs the manual, LLM-generated, and hybrid ontology recommenders. It identifies which ontology recommendations agree with a preference learned from past benchmark outcomes and explains that choice.

## Decision procedure

1. Use the same measured solver portfolio for all three graphs. The COCO study restricts the comparison to the archived GA and PSO variants. The OR-Library study uses the local GA and simulated annealing implementations.
2. Run the repository's three ranked SPARQL previews. The manual condition uses the corrected MHv4 graph. Encode an approximate optimization request in each graph's vocabulary and include hard constraints for job shop. The query's input portfolio is restricted to the measured variants. Time limits in seconds and evaluation-count budgets are distinct inputs, so the learned job-shop model receives the evaluation budget without an added real-time assertion in the graph. Within each graph, retain all solvers tied at its best score.
3. Use the held-out benchmark model to predict which solver will perform better for the problem. Use the landscape model on COCO and the budget-only model on OR-Library. Use the graph's top tier to identify whether the source supports that solver. The score in the model explanation is a solver probability. SPARQL scores are used to form each source's own tier.
4. Recommend an ontology when it alone supports the model's choice. Report a shared answer when multiple sources support it. Abstain when the model favors a solver absent from every first tier. The numerical explanation replays the learned score. The optional LLM words the verified model explanation.

Benchmarks define what better means. COCO uses normalized expected evaluations to reach objective gap 0.01. OR-Library uses median makespan at the requested evaluation budget. The output shows each source's top tier, query score, query-match indicators, ontology and query fingerprints, and the reason for following a source or abstaining. Benchmark results for the held-out case are used during evaluation after the decision.

## Measured results

| Measure | COCO BBOB | OR-Library job shop |
| --- | ---: | ---: |
| Cases | 120 | 57 |
| Cases with a unique measured solver winner | 92 | 57 |
| One source supported the model | 106 | 0 |
| Multiple sources supported the model | 14 | 19 |
| Abstentions | 0 | 38 |
| Correct decisions among followed decisive cases | 65/92 | 13/19 |
| Correct model choices before the source check | 65/92 | 48/57 |
| Manual source retains measured winner in its first tier | 22/92 | 16/57 |
| LLM-generated source retains measured winner in its first tier | 70/92 | 16/57 |
| Hybrid source retains measured winner in its first tier | 22/92 | 16/57 |

The source count uses all evaluated cases, including 28 COCO cases where neither solver reached the target. Accuracy uses only decisive comparisons. These results describe the tested request profiles and matched solver portfolios.

Each graph receives the same query profile across cases within a benchmark in this pilot. Its first tier is constant within that benchmark. The learned model supplies the variation across problems and evaluation budgets.

For five-dimensional COCO function 1, the manual and hybrid queries rank GA first. The LLM-generated query ranks PSO first. The held-out model favors PSO with probability 0.785, so the layer recommends following the LLM-generated ontology for that case. The archive reports normalized expected evaluation costs of 116.66 for PSO and 2,129.50 for GA. Across the whole COCO pilot, following the LLM-generated source every time was a stronger baseline.

For LA01 at 500 evaluations, all three sources rank GA first, while the model favors simulated annealing. The final layer abstains and shows why. OR-Library exposes a shared candidate-ranking limitation across the three sources for the tested request. A learned model can identify a solver outside their first tiers. The final-layer recommendation still requires a source that supports the learned choice.

## Reproduce

Generate the two learned model reports as described in [the learned selector study](LEARNED_XAI.md), then run from the repository root.

~~~powershell
python -m research.ontology_choice evaluate $cocoReport --out (Join-Path $work 'ontology-choice-coco.json')
python -m research.ontology_choice evaluate $jobshopReport --out (Join-Path $work 'ontology-choice-jobshop.json')
python -m research.ontology_choice select $cocoReport --function 1 --dimension 5
python -m research.ontology_choice select $jobshopReport --instance la01 --budget 500
~~~

With the optional local model installed, either select command also accepts the same --explain-with checkpoint argument described in the learned selector study.

# Explainable machine-learned solver selection

This research package evaluates which of the manual, LLM-generated, and hybrid ontology recommendations to follow for a benchmark problem. A logistic model learns from recorded solver outcomes. The final layer runs the three ontology queries, then uses the model to explain which first tier supports its preferred solver. The optional local LLM formulates the verified explanation for readers.

| Command | Purpose |
| --- | --- |
| python -m research.ontology_choice | Run all three ontology queries and evaluate or explain which recommendation to follow |
| python -m research.learned_selector | Evaluate GA versus PSO on COCO BBOB and replay saved predictions |
| python -m research.learned_jobshop | Evaluate GA versus simulated annealing on OR-Library and replay saved predictions |
| python -m research.mplib_coverage | Verify catalog coverage against the published MPLIB1 solver portfolio |
| python -m unittest discover -s research -t . -q | Run the regression tests |

See the [final-layer protocol and results](ONTOLOGY_CHOICE.md). The [learned selector study](LEARNED_XAI.md) documents the benchmark models, measured baselines, and how to generate the input reports.

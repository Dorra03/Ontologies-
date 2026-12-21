# Explainable machine-learned solver selection

This research package evaluates logistic-regression solver selection on two benchmark portfolios. The model learns from recorded solver outcomes. Each prediction includes an exact feature-by-feature explanation of the fitted score. The COCO study also measures the effect of features extracted from the three repository ontologies. An optional local LLM formulates the verified explanation for readers.

| Command | Purpose |
| --- | --- |
| python -m research.learned_selector | Evaluate GA versus PSO on COCO BBOB and replay saved predictions |
| python -m research.learned_jobshop | Evaluate GA versus simulated annealing on OR-Library and replay saved predictions |
| python -m research.mplib_coverage | Verify catalog coverage against the published MPLIB1 solver portfolio |
| python -m unittest discover -s research -t . -q | Run the regression tests |

See the [study protocol, measured results, and exact reproduction commands](LEARNED_XAI.md). The learned selectors matched or underperformed the training-only baselines in these experiments. The evaluation includes grouped holdouts, output-level explanation checks, and a comparison with and without ontology features.

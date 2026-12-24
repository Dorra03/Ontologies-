# Learned solver selection with exact explanations

The selector fits an L2-regularized logistic regression to predict the better of two measured solver implementations. Each prediction exposes its fitted intercept, feature coefficients, standardized feature values, and signed contributions to the model's log odds. The decision uses the probability from that fitted model.

The [final ontology choice layer](ONTOLOGY_CHOICE.md) uses these predictions to decide which of the three ontology query results to follow. This document covers the model and benchmark evaluation that support that layer.

## Protocol

For every held-out group, fit feature scaling and classifier weights using the training groups. Use the same optimizer and regularization strength in every fold. Benchmark outcomes supply the training labels. The evaluations are exploratory. An initial benchmark audit informed the choice of solver portfolios, metrics, and checkpoints.

### COCO BBOB

- Use the [BBOB 2009 normalized expected evaluation counts](https://numbbo.github.io/ppdata-archive/bbob/2009/pptables.html) for Nicolau's binary GA and El-Abd and Kamel's PSO at objective gap 0.01. There are 120 function–dimension pairs, of which 92 have a unique better solver. The remaining 28 have no target success for either submission. Exclude those 28 from binary training and accuracy, and retain them when reporting coverage.
- Sample the actual BBOB objective functions with [COCO's experiment library](https://pypi.org/project/coco-experiment/2.8.2/). For each dimension _d_, generate 5d Latin-hypercube points in the inner 80% of the box. Pair them with step perturbations of length 0.1 in dimensionless box coordinates. Use the resulting 10d objective values per instance to derive rank fit to linear coordinates, additional rank fit from coordinate squares, mean nearby rank change, and the lower half's share of the 10th-to-90th percentile range. Use the componentwise median across instances 1–5 for each function–dimension pair. Record the sample cost separately from archived evaluation counts. [Landscape-analysis context](https://arxiv.org/abs/1711.08921)
- Run 24 leave-one-function-out folds. Use dimension alone, dimension plus landscape features, and the same landscape model plus each ontology's mapped solver facts. Function IDs identify splits and records. The training-majority comparator chooses the variant with more wins on the other functions. The RDF facts are exported with provenance. All the current mapped bits are constant across the BBOB pairs within each ontology condition.

### OR-Library job shop

- Run paired GA and simulated annealing on the three Fisher–Thompson instances and the first two Lawrence instances in each five-instance size group. Use ten paired seeds and 24 shared initial sequences per seed. Label the lower median makespan at each checkpoint of 250, 500, and 1,000 evaluations. The records cover 19 instances and 57 instance–budget pairs. Reference optima provide a check on the feasible schedules. [OR-Library instance description](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/jobshopinfo.html) · [JSPLIB optimum metadata](https://github.com/tamy0612/JSPLIB/blob/master/instances.json)
- Hold out all instances with the same job–machine dimensions at once, giving nine folds. Compare a learned model using only the requested budget with one using budget, numbers of jobs and machines, variation in machine workloads, and variation in operation duration. The training-majority comparator chooses the solver with the most training wins at the requested budget. This gives the comparator access to the same budget information.
- The early checkpoints are observations within runs designed to continue to 1,000 evaluations. The results characterize these two solver implementations and this protocol.

Both local heuristics encode a sequence of job IDs and construct a feasible schedule by appending each operation once its job and machine are available. GA uses a population of 24, tournament selection, job-subset crossover, and swap mutation. Simulated annealing starts from the best shared initial sequence and uses swap proposals with geometric cooling and Metropolis acceptance. The runner counts candidate schedule evaluations, including initial sequences and repeats, and checks the final schedules for precedence, overlap, and makespan consistency.

## Results

| Benchmark | Method | Correct held-out solver choices |
| --- | --- | ---: |
| COCO BBOB | Training-majority baseline | 70/92 |
| COCO BBOB | Learned dimension model | 70/92 |
| COCO BBOB | Learned landscape model | 65/92 |
| COCO BBOB | Learned landscape model plus any of the three current ontologies | 65/92 |
| OR-Library | Budget-matched training-majority baseline | 48/57 |
| OR-Library | Learned budget-only model | 48/57 |
| OR-Library | Learned budget and instance-feature model | 45/57 |

On COCO, the landscape model selected a variant with finite published expected evaluation count on 85 of the 92 reachable pairs, compared with 88 for the training-majority baseline. Adding the existing ontology facts changed no selections, with a maximum absolute change in model probability below 0.000000001. Each graph's binary evidence vector describes the same candidates across every continuous problem. These ontology facts do not supply problem-varying information to this statistical task.

On OR-Library, the learned budget-only model matched the baseline at each checkpoint. Their mean excess median makespan relative to the better of the two measured variants was 0.30%, compared with 0.49% for the model that also used instance features. The learned pilots establish a reproducible explanation method. They do not provide evidence of improved selection over these baselines. The benchmark units are 24 distinct functions and 19 distinct scheduling instances. The dimensions and budgets are repeated observations within those units.

## MPLIB1 catalog coverage

The coverage audit reads the v1.0 workbook's total portfolio makespan sheet. The 11 workbook variants include six GAs that map to the same GA catalog entry. The other five variants have no direct match under the current crosswalk. Across 4,550 instances, at least one mapped variant shared the best published result on 2,418. The best result came exclusively from unmapped variants on 2,132. This is a catalog audit using the published 100,000-generation stopping rule, independent of the two learned selection experiments. [MPLIB release](https://github.com/MarioVanhoucke/MPLIB-Multi-Project-Scheduling-Library/releases/tag/v1.0) · [Comparison study](https://doi.org/10.1016/j.ejor.2022.09.033) · [Resource-buffer GA](https://doi.org/10.1016/j.ejor.2023.11.009)

## Explanation check and example

For standardized feature value $z_j$, the contribution is its fitted coefficient multiplied by $z_j$. The sum of the contributions and fitted intercept is the log odds of PSO for COCO or simulated annealing for scheduling. The logistic transform gives the reported probability. Positive terms raise the probability of that class and negative terms lower it.

Every held-out model prediction was replayed from its serialized parameters, and every probability was checked against the trained classifier. We also replaced the strongest contributing feature with its training mean and checked the resulting probability against a fresh classifier call. This one-feature model perturbation describes how the model responds to its inputs.

For the held-out 10-job, 5-machine size group, the budget-only classifier selected GA on LA01 at 250 evaluations. The budget term contributed −2.054 log odds toward simulated annealing. At 500 evaluations, the term was 0 and the same model selected simulated annealing. Its score for simulated annealing rose from 0.344 to 0.804. The example exposes the effect of the coefficient learned from the other size groups. The report records the predicted scores alongside the measured outcomes.

The COCO selector also accepts features from a new bounded objective. Its exported all-data model is separate from the models used for held-out scoring. A score estimates which archived variant the model favors conditional on a decisive outcome. Target reachability is outside the classifier's scope.

## Optional LLM formulation

Both prediction commands can pass the completed numerical explanation to a local instruction model. The classifier still supplies the solver choice, probabilities and feature effects. The renderer gives the LLM alternative phrasings for three statements. They describe the decision, the feature with the largest contribution, and the result of replacing that feature with its training mean. The decoder constrains the response to those options, and a validator checks the returned phrases before displaying them. Invalid responses use the verified default wording. Numerical predictions and benchmark scoring are independent of this presentation step.

Install the optional [model requirements](requirements-models.txt) alongside the selector requirements. Use a local instruction-tuned checkpoint with a chat template and safetensors weights. Pass its directory with the --explain-with option. The formulation includes the checkpoint digest and indicates whether the wording came from the LLM or the fallback.

The end-to-end test used [SmolLM2-135M-Instruct at revision 12fd25f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) on CPU. Both examples below returned validated LLM wording. Removing the formulation field left every prediction and attribution field identical to the corresponding run without the renderer. This checks faithful rendering for the two examples.

## Reproduce and inspect

From the repository root, install [requirements-selector.txt](requirements-selector.txt) in a Python 3.11 environment. The versions used to run the studies are recorded in each report. Source snapshots are checked by SHA-256.

~~~powershell
python -m pip install -r research/requirements-selector.txt

$work = Join-Path ([System.IO.Path]::GetTempPath()) 'learned-xai-benchmarks'
New-Item -ItemType Directory -Force $work | Out-Null
$tables = Join-Path $work 'coco-bbob-2009.html'
$cocoReport = Join-Path $work 'coco-results.json'
curl.exe --fail --location --output $tables https://numbbo.github.io/ppdata-archive/bbob/2009/pptables.html
python -m research.learned_selector evaluate $tables --out $cocoReport
python -m research.learned_selector predict $cocoReport --function 3 --dimension 5

$jobData = Join-Path $work 'jobshop1.txt'
$jobReferences = Join-Path $work 'jsplib-instances.json'
$jobshopReport = Join-Path $work 'jobshop-results.json'
curl.exe --fail --location --output $jobData https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt
curl.exe --fail --location --output $jobReferences https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances.json
python -m research.learned_jobshop evaluate $jobData $jobReferences --out $jobshopReport
python -m research.learned_jobshop predict $jobshopReport --instance la01 --budget 250 --model budget_only

python -m unittest discover -s research -t . -q
~~~

To enable formulation after generating the two reports, install the model requirements and pass the local checkpoint directory.

~~~powershell
python -m pip install -r research/requirements-models.txt
$checkpoint = 'path\to\local\chat\checkpoint'
python -m research.learned_selector predict $cocoReport --function 3 --dimension 5 --explain-with $checkpoint
python -m research.learned_jobshop predict $jobshopReport --instance la01 --budget 250 --model budget_only --explain-with $checkpoint
~~~

For the catalog audit, extract the workbook from the MPLIB1 release.

~~~powershell
$workbook = 'path\to\MPLIB1 (Parameters and BKS).xlsx'
python -m research.mplib_coverage $workbook --out (Join-Path $work 'mplib1-coverage.json')
~~~

For a new bounded objective, call the probe_objective function from landscape_features with the objective callable and its lower and upper bound vectors. Save the returned feature dictionary as JSON. Run the COCO predict command with the report and the --features path. The report contains readable model parameters so inference can replay the trained model without refitting.

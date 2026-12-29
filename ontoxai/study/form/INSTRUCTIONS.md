# Short expert form (about 40 minutes)

Thank you for helping. Two parts; Part B is optional.

## Part A: is this algorithm a good choice for this problem? (134 rows, 16 problems)

Open `A_labels.csv`. For each row, write one letter in `label(R/A/W/X)`:

- **R** relevant: a first choice you would expect in the literature for this problem
- **A** acceptable: reasonable, would work
- **W** weak: possible, but a poor choice
- **X** inappropriate: would mislead a practitioner (for example a heuristic where a proven
  optimum is required, or a single-objective method for a many-objective problem)

Judge each algorithm on its own; the order is random and does not reflect any system.
Use `comment` for anything you are unsure about.

The problems:

- **C3** Graph colouring, 1000-vertex dense random graph: Assign one of k colours to each of 1000 vertices so that no two adjacent vertices share a colour, using as few colours as possible. Conflicts are not allowed in the final answer. The search space has many plateaus.
- **C2** 0-1 knapsack, 200 items: Choose which of 200 items to pack so that total value is maximised while total weight never exceeds the capacity. Each item is either taken or left. A good, not necessarily optimal, selection is enough.
- **K4** Discrete truss sizing: Choose a cross-section from a catalogue for each of 25 truss members to minimise weight under stress and displacement limits. Each design check runs a structural analysis.
- **K1** Pressure vessel design: Minimise the material cost of a cylindrical pressure vessel with four design variables, two of which are plate thicknesses available only in discrete steps. Safety code inequalities must hold.
- **F1** Sphere function, 5 dimensions: Minimise a smooth bowl-shaped function of five real variables with a single optimum. Function values are cheap and exact.
- **F5** Hyperparameter tuning with a tight budget: Tune six hyperparameters (some integer, some real) of a deep model. One evaluation is a training run of 20 minutes with noisy validation accuracy, and only 50 evaluations are affordable.
- **D1** Moving peaks benchmark: Track the highest of several peaks in a ten-dimensional continuous landscape whose peaks move and change height every few thousand evaluations.
- **D3** Dynamic VRP with online orders: New delivery requests arrive during the day and must be inserted into running routes within seconds, without breaking capacity or time windows.
- **L5** Direct policy search over 100000 network weights: Optimise the 100000 weights of a control policy network directly from episode returns, which are noisy and require simulating an environment. Massive parallel hardware is available.
- **L1** 1000-dimensional large-scale continuous benchmark: Minimise a partially separable function of 1000 real variables with a budget of three million evaluations.
- **M5** Bi-objective routing: distance and emissions: Plan capacity-limited delivery routes that trade off distance driven against CO2 emissions, which depend on load and speed. Provide a set of non-dominated route plans.
- **M2** Bi-objective flow shop: makespan and tardiness: Sequence 50 jobs in a flow shop, trading off total completion time against total tardiness. The planner wants several Pareto-optimal sequences to choose from.
- **R1** Capacitated VRP, 100 customers: Serve 100 customers from one depot with identical trucks. Truck capacity can never be exceeded. Minimise the total distance driven; near-optimal is acceptable.
- **R6** Pickup and delivery with stochastic demand, simulation-evaluated: Vehicles pick up and deliver goods whose quantities are only known as distributions. Each plan is evaluated by a slow Monte Carlo simulation of recourse costs. Capacity and pairing constraints are strict.
- **S4** Flexible job shop: Each operation can run on any of several eligible machines, so the solver must both assign machines and sequence operations. Precedence and machine capacity are strict. Minimise makespan.
- **S6** Resource-constrained project scheduling, 120 activities: Schedule 120 project activities with precedence relations and renewable resources of limited capacity. Resource limits may never be exceeded. Minimise project duration.

## Part B (optional): explanations (12 items)

Read `explanations.md`. For each item, rate in `B_explanations.csv` from 1 (strongly
disagree) to 5 (strongly agree):

- **B1** The reasons given are correct statements about the algorithm and the problem.
- **B2** These reasons would help me decide whether to use the algorithm.

Return the two CSV files. Please do not discuss the items with other annotators before
returning them.

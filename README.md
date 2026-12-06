# Smart Traffic Management with GA, GP and Ensemble Learning

Machine Learning course, individual project, **Project C: Intelligent Traffic Management and Traffic Light Optimization**.

The goal is to reduce waiting and congestion at a signalised intersection. A Genetic Algorithm (GA) tunes a fixed signal plan, Genetic Programming (GP) evolves adaptive signal rules, and an ensemble of models predicts traffic demand to support the decisions. Every method runs on the same simulated intersection and is judged on the same held-out traffic scenarios.

## Status

| Part | What | Status |
|---|---|---|
| 1 | Simulation environment, scenarios, baseline | done |
| 2 | GA: optimise the four green durations | done |
| 3 | GP: evolve adaptive signal-control rules | done |
| 4 | Ensemble: predict traffic volume, compare with single models, use it to switch controllers | done |
| 5 | Evaluation of all methods on the TEST scenarios, re-seeded hours and a load sweep; conclusions | done |

## Setup

Everything installs with pip, including the SUMO simulator, so nothing else is needed. Use Python 3.12 (`python`, not the `py` launcher, which starts 3.13):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On import, `libsumo` prints a notice that the installed `pyarrow` (24.0.0, inherited from the global Python) might be incompatible; the code hides it. Results were identical to TraCI's on all 18 baseline runs.

## Running

```powershell
.venv\Scripts\python -m traffic.scenarios     # list the TRAIN and TEST scenarios
.venv\Scripts\python run_baseline.py          # Part 1: evaluate the baseline
.venv\Scripts\python run_ga.py                # Part 2: run the GA (30-60 min; --quick for a smoke test)
.venv\Scripts\python run_gp.py --pop 40       # Part 3: run the GP (about 35 min; --quick for a smoke test)
.venv\Scripts\python run_ensemble.py         # Part 4: prediction ensemble and forecast-switched control (about 1 min)
.venv\Scripts\python run_evaluation.py       # Part 5: final comparison of all methods (about 1.5 min)
```

Both experiments save each finished run in `results/ga_partial/` or `results/gp_partial/`. Running the command again reuses those runs and only redraws the tables and figures (under a minute for the GP).

The road network is built automatically on first use. To rebuild it after changing `traffic/network.py`, run `.venv\Scripts\python -m traffic.network`.

To watch a scenario in SUMO's graphical interface (press the green play button):

```powershell
.venv\Scripts\sumo-gui -n sumo\intersection.net.xml -r (Get-ChildItem sumo\routes\medium_*.rou.xml).FullName
```

## Project layout

```
traffic/                 the project's Python package
  config.py              paths and the location of SUMO
  network.py             intersection geometry, lanes, signal phases -> sumo/intersection.net.xml
  scenarios.py           traffic demand: TRAIN scenarios (for evolution) and TEST scenarios (held out)
  simulation.py          runs one scenario under one controller and measures it
  objective.py           the cost shared by GA and GP (waiting time, longest queue, unfinished vehicles)
  runner.py              runs many simulations in parallel and counts their cost
  ga.py                  Part 2: genetic algorithm (chromosome, operators, evaluation cache, random-search check)
  gp.py                  Part 3: genetic programming (program trees, operators, the GP signal controller)
  prediction.py          Part 4: demand data, features, single models and ensembles
  hybrid.py              Part 4: controller that switches between the GP rule and the GA plan on the forecast
  controllers.py         signal controllers: FixedTime (baseline, GA), Actuated (SUMO reference)
  plotting.py            shared figure style (each method keeps one colour)
run_baseline.py          Part 1 experiment
run_ga.py                Part 2 experiment
run_gp.py                Part 3 experiment
run_ensemble.py          Part 4 experiment
run_evaluation.py        Part 5 final evaluation
sumo/                    SUMO input files (generated; routes/ is recreated on demand)
results/                 CSV tables and figures produced by the experiments
  gp_v1/                 the first GP attempt (without duplicate removal), kept for comparison
```

## Part 1: environment, scenarios and baseline

### Why SUMO

[SUMO](https://eclipse.dev/sumo/) (Simulation of Urban MObility) is an open-source microscopic traffic simulator from the German Aerospace Center (DLR) [1]. It is widely used in traffic-signal research, and it suits this project for four reasons:

- **Microscopic.** It moves every vehicle individually with a car-following model [2] and lane changing, so queues, waiting times and throughput come from realistic vehicle behaviour rather than formulas.
- **Controllable from Python.** Through TraCI/libsumo [3], a Python program can read the traffic state and switch the signal every simulated second. The GP's adaptive rules need exactly that.
- **Repeatable.** With a fixed random seed a run is deterministic, so every method can be compared on identical traffic.
- **Easy to install.** It installs with pip on Windows (`eclipse-sumo`, `libsumo`), and libsumo runs it in-process, fast enough for the thousands of runs that GA and GP need.

### Road layout

One four-arm intersection, right-hand traffic, 50 km/h, 500 m arms:

```
                N
                |
         W ---- C ---- E        C = signalised junction
                |
                S
```

| | Lanes |
|---|---|
| Each approach (N2C, E2C, S2C, W2C) | lane 0: right turn + straight, lane 1: straight, lane 2: dedicated left-turn lane |
| Each exit (C2N, C2E, C2S, C2W) | 2 lanes |

### Signal phases

The signal cycles through four green phases, each followed by a 3 s yellow. Left turns move only in their own protected phase, so no green phase lets conflicting movements cross.

| # | Phase | Green for | Baseline green |
|---|---|---|---|
| 0 | NS_THROUGH | north + south approaches: straight and right | 30 s |
| 1 | NS_LEFT | north + south approaches: left | 10 s |
| 2 | EW_THROUGH | east + west approaches: straight and right | 30 s |
| 3 | EW_LEFT | east + west approaches: left | 10 s |

### Traffic scenarios

Vehicles arrive at random. In every second, a vehicle appears on each movement with probability *rate / 3600*, which gives approximately Poisson arrivals. Turning shares are 20 % right, 60 % straight and 20 % left. A scenario's seed fixes every vehicle's arrival time and route, so **all methods face exactly the same vehicles**.

- **TRAIN** scenarios are the only ones GA and GP may use to compute fitness.
- **TEST** scenarios are held out for the final comparison. They use different seeds, and three of them have demand patterns that never appear in training.

| Set | Scenario | Demand per approach (veh/h) | Seed |
|---|---|---|---|
| TRAIN | train_balanced | 550 on all four | 1 |
| TRAIN | train_ns_heavy | N/S 700, E/W 350 | 2 |
| TRAIN | train_rush | 300 → 525 → 750 → 750 → 525 → 300 (10-min steps) | 3 |
| TEST | low | 300 on all four | 101 |
| TEST | medium | 550 on all four (new random draw) | 102 |
| TEST | high | 800 on all four (heavier than any training scenario) | 103 |
| TEST | ew_heavy | N/S 350, E/W 700 (the opposite of training) | 104 |
| TEST | shifting | N/S busy for 30 min, then E/W busy (700 / 300) | 105 |
| TEST | rush | 300 → 550 → 800 → 800 → 550 → 300 (10-min steps) | 106 |

Each scenario lasts one hour. After that the simulation keeps running with no new arrivals until the network is empty, for at most 15 minutes, so a controller can't hide the queues it leaves behind.

### Metrics

Every method is measured the same way (`traffic/simulation.py`):

| Metric | Meaning |
|---|---|
| `avg_wait_s` | Average time a vehicle spends stopped (speed < 0.1 m/s), including time waiting to enter the network when a queue reaches back to the start of its approach. **Main objective for GA and GP.** |
| `avg_travel_time_s` | Average time from scheduled departure to leaving the network |
| `avg_queue_veh` | Stopped vehicles per approach, averaged over the hour |
| `max_queue_veh` | Longest queue on any approach during the hour |
| `throughput_vph` | Vehicles that completed their trip during the hour |
| `unfinished` | Vehicles still in the network, or waiting to enter it, at the end |

### Baseline

**Fixed-time control** with a typical untuned plan: greens of 30/10/30/10 s plus four 3 s yellows, a 92 s cycle that never changes. The GA (Part 2) will optimise these same four durations.

As a **reference** only, SUMO's built-in **actuated** control is also evaluated [4]. It extends each green, between 5 s and 45 s (through) or 20 s (left), while detectors keep seeing vehicles arrive. It is the classic adaptive method used in practice, so it is the bar the GP-evolved rules should beat.

### Results

Average waiting time per vehicle and average queue per approach on the TEST scenarios (from `results/baseline_test.csv`):

| Scenario | Fixed-time wait (s) | Actuated wait (s) | Fixed-time queue (veh) | Actuated queue (veh) |
|---|---|---|---|---|
| low | 21.6 | 9.9 | 1.7 | 0.8 |
| medium | 23.6 | 13.2 | 3.5 | 2.0 |
| high | 32.4 | 21.4 | 7.2 | 4.7 |
| ew_heavy | 26.8 | 12.5 | 3.9 | 1.8 |
| shifting | 25.7 | 11.9 | 3.5 | 1.6 |
| rush | 35.0 | 17.7 | 5.3 | 2.7 |

- The fixed plan waits longest under the heavy and peaked loads (`rush`, `high`).
- Actuated control cuts average waiting by roughly 34-54 % compared with the fixed plan.
- Throughput is almost identical for both, because neither is saturated: every vehicle finishes its trip. Waiting time and queue length are the metrics that separate the methods.
- Checked: repeated runs give identical metrics, no vehicle is left unfinished, and the average waiting time agrees with SUMO's own `WaitingTime` statistic.

![Stopped vehicles over time](results/baseline_queues.png)

## Part 2: Genetic Algorithm for signal timing

The GA tunes the **green durations of the fixed-time plan**, the same plan the baseline uses with untuned values. The code is in `traffic/ga.py`, the shared objective in `traffic/objective.py` and the experiment in `run_ga.py`.

### Chromosome

Four integer genes, one per phase, in the fixed signal order:

```
[ g0 = NS_THROUGH , g1 = NS_LEFT , g2 = EW_THROUGH , g3 = EW_LEFT ]      baseline = [30, 10, 30, 10]
```

- Each gene is a green time in seconds, between **5 s and 60 s**. The minimum keeps every movement served in every cycle and long enough for a queue to start moving; the maximum stops one phase from taking over the junction.
- The 3 s yellow after each phase is fixed, so the **cycle length** is `g0 + g1 + g2 + g3 + 12` s. The GA therefore optimises the cycle length implicitly, along with how it is split between the phases.
- There are 56⁴ ≈ 9.8 million possible plans and each one costs three simulations, so testing them all is not practical.

### Fitness (to minimise)

Mean cost over the three **TRAIN** scenarios. The test scenarios are never used. Cost of one scenario:

```
cost = avg_wait_s  +  0.5 × max_queue_veh  +  1000 × (unfinished vehicles / all vehicles)
```

| Term | Why it is included |
|---|---|
| `avg_wait_s` | Delay per vehicle: the quantity drivers experience and the main measure of congestion. It follows average queue length and travel time closely, so those are not added again. |
| `0.5 × max_queue_veh` | Penalises a plan that averages well but lets one approach back up, which would block upstream roads. A 20-vehicle peak adds 10 s, the same size as the differences between methods. |
| `1000 × unfinished share` | A plan that cannot clear the demand would look better than it is, because the waiting of vehicles still stuck is cut off when the run ends. This term makes 1 % stuck vehicles cost 10 s, so such plans lose. |

Throughput is **not** in the fitness: every reasonable plan clears this demand, so it is nearly identical for all methods and gives no signal (see the baseline results). The weights were chosen so the terms are of similar size, not tuned.

### Operators

| Operator | Choice | Reason |
|---|---|---|
| Initial population | 24 plans, each gene uniform in [5, 60] | Unbiased start; the baseline plan is *not* inserted, so the GA has to find good plans itself |
| Selection | Tournament of 3 (as in Labs 6 and 7) | Needs no fitness scaling, works directly for minimisation, and one number sets the selection pressure |
| Crossover (80 %) | Blend crossover (BLX-0.3): each child gene is drawn uniformly between the parents' genes, widened by 30 % each side, then rounded | Genes are quantities with a smooth effect on delay, so a child between two good plans is usually a good plan, and the widening lets the search go slightly past the parents. One-point crossover on 4 genes would only copy halves of parents |
| Mutation | Each gene with probability 0.25 gets Gaussian noise (σ = 6 s), then rounded and clipped to [5, 60] | Small steps refine a plan; occasional large steps leave poor regions |
| Elitism | The 2 best plans survive unchanged | Best fitness can never get worse; their fitness is not simulated again |
| Stopping | 20 generations | Fixed budget, so cost is known in advance and comparable across runs |

Plans already evaluated are kept in a cache, so the cost below counts **distinct plans**.

### Sanity checks

- **Three independent GA runs** (seeds 0, 1, 2), to show the result does not depend on luck. The plan with the best *training* fitness is the one carried forward.
- **Random search with the same number of distinct plans** for each run. If the GA is doing real work, it should beat this.
- Simulations run on 6 worker processes. Results are identical to running them one by one, because every scenario fixes all random draws.


### Results

Run with `.venv\Scripts\python run_ga.py`. Tables and figures are in `results/` (`ga_test.csv`, `ga_cost.csv`, `ga_history.csv`, `ga_best.json`, `ga_convergence.png`, `ga_vs_baseline.png`).

**The plan the GA found** (best training fitness of the three runs, seed 0):

| Plan | NS through | NS left | EW through | EW left | Cycle |
|---|---|---|---|---|---|
| Baseline (untuned) | 30 s | 10 s | 30 s | 10 s | 92 s |
| **GA** | **12 s** | **7 s** | **11 s** | **7 s** | **49 s** |

The GA roughly halved the cycle. A likely reason is that with a 92 s cycle every driver who arrives on red waits through a long red, whereas a 49 s cycle shortens that wait, and the demand here is below the junction's capacity, so the extra yellow time per hour costs little. (This explanation was not tested separately.)

**Held-out TEST scenarios: average wait per vehicle (s)**

| Scenario | Fixed-time baseline | **GA plan** | GA vs baseline | SUMO actuated (reference) |
|---|---|---|---|---|
| low | 21.6 | 13.3 | -38 % | 9.9 |
| medium | 23.6 | 14.0 | -41 % | 13.2 |
| high | 32.4 | 21.9 | -33 % | 21.4 |
| ew_heavy | 26.8 | 15.9 | -41 % | 12.5 |
| shifting | 25.7 | 16.7 | -35 % | 11.9 |
| rush | 35.0 | 18.3 | -48 % | 17.7 |
| **mean** | **27.5** | **16.7** | **-39 %** | **14.4** |

Mean over the six TEST scenarios, other metrics: average queue 4.2 → 2.6 vehicles (actuated 2.3), longest queue 21.0 → 16.2 (actuated 16.0), travel time 111.6 s → 100.8 s (actuated 98.0 s). Throughput is the same for all three (about 2,097 veh/h) and no vehicle is left unfinished.

![Average waiting time on the TEST scenarios](results/ga_vs_baseline.png)

**Does the GA really search, and is the result stable?**

| | GA seed 0 | GA seed 1 | GA seed 2 | Random search (3 runs) |
|---|---|---|---|---|
| Best plan found | 12/7/11/7 | 17/9/14/11 | 11/7/10/6 | 22/9/19/17, 23/16/17/12, 17/12/17/19 |
| Best training cost | 22.99 | 26.54 | 23.37 | 33.49, 31.80, 35.39 |
| Mean TEST wait of that plan (s) | 16.7 | 19.4 | 18.0 | not tested |

- All three GA runs end well below the baseline plan's training cost (37.5), at 23.0–26.5. Random search with the same number of plans reaches only 31.8–35.4, only modestly better than the untuned baseline, so the GA's improvement comes from the search and not from luck.
- The three runs find similar plans (short cycle, similar split between phases) but not identical ones, and the second run was still improving when it stopped. More generations would probably help it a little.
- The three runs rank the same way on training cost and on TEST wait (seed 0, then seed 2, then seed 1), and every GA run's plan beats the baseline on TEST (16.7 to 19.4 s against 27.5 s). There is no sign of overfitting to the training scenarios.

![GA convergence](results/ga_convergence.png)

**Computational cost**

| | GA seed 0 | GA seed 1 | GA seed 2 |
|---|---|---|---|
| Fitness calls (24 plans × 20 generations) | 480 | 480 | 480 |
| Distinct plans simulated (rest came from the cache) | 353 | 395 | 395 |
| SUMO simulations (3 per plan) | 1,059 | 1,185 | 1,185 |
| Wall time on 6 worker processes | 5.0 min | 5.7 min | 10.9 min |

The simulation counts are exact and do not depend on the machine. The wall times do depend on what else the PC is doing: the third run took twice as long as the first two for the same number of simulations, and the cause of that slowdown was not investigated. Expect roughly 5-11 minutes per GA run. Random search needed the same number of simulations but took longer (9-19 min, and 3,300-6,650 CPU-seconds against 1,700-3,800 for the GA runs), probably because many random plans are very bad and leave queues that take longer to simulate.

**Reproducibility check.** By accident, a second copy of this experiment re-ran GA seeds 0 and 1 and found exactly the same plans and costs (12/7/11/7 at 22.99, and 17/9/14/11 at 26.54), although the two copies shared the CPU and ran at different speeds. The results do not depend on timing.

### What the GA cannot do

A tuned fixed plan is still blind to the traffic. The remaining gap to actuated control is smallest when demand is balanced and steady (`medium`, `high`, `rush`: 0.5-0.8 s). It is largest when demand is unbalanced between the two roads (`ew_heavy`, 3.4 s) or changes during the hour (`shifting`, 4.8 s), which a plan with fixed green times cannot follow, and also at low load (`low`, 3.4 s), probably because actuated control can end a green early when the queue has gone. The GA's plan was tuned on loads up to 750 vehicles per hour per approach and was still fine at 800 on `high`; at demand much closer to the junction's capacity a cycle as short as 49 s might not keep up, but that was not tested. Reacting to the actual queues is the job of the GP controller in Part 3.

## Part 3: Genetic Programming for adaptive signal control

The GA tunes numbers in a plan that never changes. The GP evolves a **program**: a formula that looks at the traffic as it is *right now* and decides which phase gets green. The code is in `traffic/gp.py` and the experiment in `run_gp.py`.

### What the program does

Every second, once the current green has lasted at least 5 s, the controller reads the traffic and gives each of the four phases a **priority score** by running the evolved program once per phase. The phase with the highest score gets green. If it is not the phase that is green now, the controller shows a 3 s yellow and then switches. A tie keeps the current phase, otherwise it goes to the phase that has waited longest.

### Information available to the program (terminals)

Computed separately for the phase being scored, from the lanes that phase would serve:

| Terminal | Meaning |
|---|---|
| `Q` | **Queue**: stopped vehicles on those lanes |
| `W` | **Waiting**: total seconds those stopped vehicles have waited so far |
| `N` | Vehicles on those lanes, moving or stopped (demand that is arriving) |
| `A` | **Age**: seconds since this phase last had green (0 if it is green now) |
| `G` | Green time so far, if this phase is green now (else 0) |
| `C` | 1 if this phase is green now, else 0 |
| `X` | Queue on the lanes of all the *other* phases (competing demand) |
| constant | Random number between -5 and 5 |

### Function set (7)

| Function | Meaning |
|---|---|
| `+`, `-`, `*` | Arithmetic |
| `/` | Protected division: `a / b`, or 1 when `b` is almost 0, so no program can crash |
| `max`, `min` | Larger or smaller of two values |
| `IF a > 0 THEN b ELSE c` | Conditional: lets a program behave differently in different situations |

### Safety rules (enforced by the controller, so no evolved program can break them)

- A phase stays green for **at least 5 s and at most 60 s** (the same limits the GA was given).
- Every change of phase goes through a **3 s yellow**.
- Phases never conflict: the signal phases are mutually exclusive by construction, with protected left turns.
- A phase with vehicles waiting that has been red for **120 s** is served next, so a bad rule cannot starve an approach.

### Program size limits

At most **6 levels** and **40 nodes**. Offspring that break the limits are rejected and retried.

### Fitness (to minimise)

```
fitness = mean over the 3 TRAIN scenarios of  [ avg_wait + 0.5 × longest queue + 1000 × unfinished share ]   (same cost as the GA)
          + 0.03 × number of nodes in the program
```

The first part is exactly the GA's objective (`traffic/objective.py`), so the two methods are judged by the same measure. The second part is a **parsimony penalty**: each node costs 0.03 s, so a 40-node program pays 1.2 s and must earn it back by controlling traffic better. This discourages needlessly complex programs and keeps them readable.

During evolution only, a simulation is stopped early if more than 300 vehicles are stopped or waiting (the untuned baseline peaks at 71 in the worst scenario). That run gets a fixed cost of 500 s. It saves time on random programs that gridlock the junction, and the final comparisons never use it.

### Evolution (as in Lab 7)

| Part | Choice |
|---|---|
| Initial population | 40 random programs, ramped half-and-half, depth 2-4, all different |
| Selection | Tournament of 3 |
| Crossover (80 %) | Subtree crossover: a random subtree of one parent is replaced by a random subtree of the other. A function node is picked 90 % of the time, as in Koza's GP |
| Mutation | Subtree mutation (15 %): a random subtree is replaced by a new random one of depth up to 3. Constant mutation (15 %): one constant gets Gaussian noise (σ = 1) |
| Elitism | The 2 best programs survive unchanged |
| No duplicates | A child identical to a program already in the new population is rejected and bred again; after 3 failures it is mutated, and as a last resort a new random program is added. So every generation holds 40 different programs (see *First attempt* below for why) |
| Stopping | 20 generations |

Programs already evaluated are cached, so the cost below counts **distinct programs**.

### Sanity checks

- **Three independent GP runs** (seeds 0, 1, 2). The program with the best *training* fitness is carried forward; the test scenarios are never used to choose.
- **Random programs with about the same number of distinct programs** as one GP run (one check, seed 1000). If evolution does real work, it should beat them.
- The chosen program is also **simplified for display** (constant folding and dead-branch removal), and the simplified version is run on the test scenarios to confirm that it behaves identically.

### First attempt, and why duplicates are now removed

The first version had no duplicate check and a population of 50 (its outputs are kept in `results/gp_v1/`). Two of its three runs got stuck: the one-node program `Q` ("give green to the biggest queue") was good enough to fill the population with copies of itself, so tournaments only ever compared `Q` with `Q`. Those runs simulated only 223 and 226 distinct programs out of 1,000 fitness calls, and their best cost never improved after generation 0. The third run found `min(G, max(Q, C) + min(-3.44, A))` (training cost 20.82, mean TEST wait 17.1 s).

The final version therefore keeps every program in a generation different (table above) and uses a population of 40, which keeps the run time about the same. All results below come from this version.

### Results

Run with `.venv\Scripts\python run_gp.py --pop 40`. Tables and figures are in `results/` (`gp_test.csv`, `gp_cost.csv`, `gp_history.csv`, `gp_best.json`, `gp_convergence.png`, `gp_vs_others.png`, `gp_queues.png`, `gp_green_share.png`), and the console output in `results/gp_run.log`.

**The three runs**

| | GP seed 0 | GP seed 1 | GP seed 2 |
|---|---|---|---|
| Best program | `(Q * (Q / C))` | `min((A - A), (-3.55 + Q))` | `min(max(-2.13, Q), (max(C, C) + (G - -3.51)))` |
| Nodes | 5 | 7 | 11 |
| Best training cost, generation 0 → 20 | 25.86 → 21.60 | 23.24 → 21.19 | 23.24 → 21.19 |
| Mean TEST wait (s) | 17.6 | 16.8 | 16.8 |

Every run improved on its starting population, and every generation held 40 different programs. Seeds 1 and 2 found different-looking programs with exactly the same cost, because they make the same decisions (see below).

**The program carried forward** (best training fitness; seeds 1 and 2 tie on cost, and seed 1's program is smaller):

```
raw:         min((A - A), (-3.55 + Q))
simplified:  min(0, Q - 3.55)
```

The simplified version was run on all six TEST scenarios and gave exactly the same results (largest difference 0.000 s).

**What it means.** Each phase's score is 0 if at least 4 vehicles are stopped on its lanes (`Q` counts whole vehicles, so `Q ≥ 3.55` means 4 or more), and negative otherwise, more negative the fewer are stopped. Together with the controller's rules this gives:

1. Keep the current green as long as at least 4 vehicles are still stopped on it (its score is already the highest possible, 0, and a tie keeps the current phase).
2. When fewer than 4 are left stopped, switch to a phase that has at least 4 stopped vehicles. If several do, they tie at 0 and the controller picks **the one that has waited longest**. This tie-break is part of the controller's design (see *What the program does*), not of the evolved program, but the program relies on it: by giving every busy phase the same score, it hands the choice to the tie-break.
3. If no phase has 4 stopped vehicles, serve the biggest queue.

The 5 s minimum and 60 s maximum green, the 3 s yellow and the 120 s starvation guard always apply. Seed 2's program behaves the same way: for a phase on red it is `min(Q, 3.51)`, which also stops growing at 4 vehicles. Seed 0's program gives a phase on red the score `Q` (the protected division `Q / 0` returns 1) and the current phase `Q × Q`, so it keeps the green while the current queue's square is the largest.

**Held-out TEST scenarios: average wait per vehicle (s)**

| Scenario | Fixed-time baseline | GA plan | **GP rules** | GP vs GA | SUMO actuated (reference) |
|---|---|---|---|---|---|
| low | 21.6 | 13.3 | **6.0** | -55 % | 9.9 |
| medium | 23.6 | 14.0 | **11.3** | -19 % | 13.2 |
| high | 32.4 | 21.9 | **36.4** | +66 % | 21.4 |
| ew_heavy | 26.8 | 15.9 | **10.8** | -32 % | 12.5 |
| shifting | 25.7 | 16.7 | **10.1** | -40 % | 11.9 |
| rush | 35.0 | 18.3 | **26.2** | +43 % | 17.7 |
| **mean** | **27.5** | **16.7** | **16.8** | +1 % | **14.4** |

Mean over the six TEST scenarios, other metrics for the GP: average queue 2.9 vehicles, longest queue 16.3, travel time 102.8 s, throughput about 2,095 veh/h, no vehicle unfinished.

![Average waiting time on the TEST scenarios](results/gp_vs_others.png)

The result is split. In the four scenarios whose demand stays at or below about 2,200 vehicles per hour, the GP rule is the best controller tested, better than the GA plan and better than SUMO's actuated control (for example 6.0 s against 9.9 s on `low`). In the two scenarios with the heaviest traffic, `high` (3,200 veh/h for the whole hour) and the peak of `rush`, it is much worse than the GA plan, and on `high` even worse than the untuned baseline. On average it ties with the GA plan.

![Stopped vehicles over time, TEST scenarios](results/gp_queues.png)

**It follows the traffic.** In the `shifting` scenario most traffic is on the north-south road for the first 30 minutes and on the east-west road after that. The GP rule moves its green time with the demand (about 65 % to north-south, then about 40 %); the GA plan cannot, and gives north-south 51 % throughout.

![Green time given to the north-south road](results/gp_green_share.png)

**Why it fails at heavy load.** It does *not* hold greens too long: in every TEST scenario its greens last 5–6 s on average and none reaches the 60 s limit. It switches very often, about 390–440 greens per hour against about 290 for the GA's 49 s cycle. On `high`, 68 % of its greens are 6 s or shorter; on `medium`, all of them are. The likely cause is that `Q` counts *stopped* vehicles. As soon as a queue starts to move, its `Q` drops below 4, so the rule ends the green after the 5 s minimum even though the platoon is still flowing. Every switch then costs a 3 s yellow plus the time the next queue needs to start moving. At low and medium load that does not matter, and the quick reaction pays off. At heavy load the junction needs all its capacity, and the lost time makes the queues grow. This explanation fits the measurements but was not tested separately. The training scenarios point the same way: the rule's cost on `train_rush` (30.8) is far above its cost on the other two (15.7 and 17.1), but the fitness is an average over the three, so a rule that is very good on the two lighter scenarios won.

**Does evolution do real work?**

![GP convergence](results/gp_convergence.png)

| | Best program | Nodes | Traffic cost | Fitness (cost + 0.03 × nodes) |
|---|---|---|---|---|
| Best GP run (seed 1) | `min((A - A), (-3.55 + Q))` | 7 | 21.19 | **21.40** |
| Random programs, same budget | `(min(max(C, 3.21), (IF N > 0 THEN Q ELSE C)) + (IF min(X, -1.6) > 0 THEN (IF X > 0 THEN N ELSE N) ELSE (C / W)))` | 20 | **20.82** | 21.42 |

In this experiment, not much more than random sampling. Each GP run improved steadily, unlike the GA's random-search check in Part 2, which stayed close to the baseline. But 541 random programs found a program with a slightly *lower* traffic cost and almost the same fitness. Its advantage over the GP rule is lost only to the size penalty: it has 20 nodes and is much harder to read. This search space evidently contains many good simple rules ("serve big queues"), so random sampling finds one too. What evolution adds here is a **small, readable** program that is as good. The first attempt showed the same picture (`results/gp_v1/`: one random-programs check found 20.75).

Training costs of the references, for comparison: fixed-time baseline 37.48, GA plan 22.99, SUMO actuated 19.80. The best GP rule (21.19) beats the GA plan in training, but not actuated control.

**Computational cost**

| | GP seed 0 | GP seed 1 | GP seed 2 | Random programs |
|---|---|---|---|---|
| Fitness calls | 800 | 800 | 800 | 600 |
| Distinct programs simulated (rest came from the cache) | 514 | 573 | 529 | 541 |
| SUMO simulations (3 per program) | 1,542 | 1,719 | 1,587 | 1,623 |
| of which stopped early (more than 300 vehicles stopped) | 241 | 105 | 120 | 308 |
| Wall time on 6 worker processes | 8.3 min | 7.4 min | 6.8 min | 8.5 min |

About 31 minutes in total. The GP simulated about as many scenarios per run as the GA (1,059–1,185) and took a similar time.

### What the GP cannot do

The rule reacts only to the traffic it can see now, and the cost it was evolved on averages light and heavy scenarios, so it is tuned for the common case and breaks down near the junction's capacity. A fixed short cycle (the GA plan) is more robust there. This suggests a combination that Part 4 can test: **predict the demand, and use the GP rule when traffic is light to moderate and the GA plan when it is heavy.**

## Part 4: Ensemble learning for traffic prediction

Part 3 ended with a clear pattern: the GP rule is the best controller at light and medium traffic and breaks down near capacity, where the GA's fixed plan holds up. Part 4 predicts the traffic of the next few minutes with an ensemble of models and uses the forecast to choose between the two. The prediction code is in `traffic/prediction.py`, the controller in `traffic/hybrid.py` and the experiment in `run_ensemble.py`.

### What is predicted

**The number of vehicles that will arrive at the junction (all four approaches) in the next 5 minutes**, as a rate in vehicles per hour. This is the quantity the controller needs: is the junction about to be heavily loaded?

The forecast is made **every minute** from the arrival counts of the past minutes, per approach, as an upstream loop detector would report them. During a simulation the controller counts these itself: a vehicle is counted on its approach the moment it is due to enter the network, even if a queue stops it from entering. A check over the first 15 minutes of `high` found every vehicle counted exactly once, 1 s after its scheduled arrival, on the right approach. No future information is used.

**Features** (11, all computed from the past only; when less history exists than a window needs, the rate uses what there is):

| Feature | Meaning |
|---|---|
| `total_rate_1min`, `_2min`, `_5min`, `_10min`, `_15min` | Arrival rate over the last 1, 2, 5, 10 and 15 minutes, all approaches (veh/h) |
| `ns_rate_5min`, `ew_rate_5min`, `ns_rate_15min`, `ew_rate_15min` | The same for each road, over 5 and 15 minutes |
| `trend_5min` | Rate over the last 5 minutes minus the rate over the 5 minutes before |
| `history_min` | Minutes of history available (up to 15), so a model can tell how much to trust the windows |

### Data

| Set | What | Size |
|---|---|---|
| Training | `PRED_TRAIN`: 120 synthetic hours with randomly changing demand. Each road starts at a random level between 150 and 850 veh/h per approach; every 5 minutes it either jumps to a new random level (probability 0.15) or drifts by about ±10 %. Seeds 2000-2119 | 6,600 minutes |
| Test | The six TEST scenarios, the same hours every controller is judged on | 330 minutes |

The training hours share no seed and no demand pattern with the TEST scenarios, and they are separate from the GA and GP training scenarios. Arrivals do not depend on how the signals are run, so building this data needs no simulation.

The arrivals are random, so even a model that knew the **true demand rate** of each scenario would still be wrong by the random scatter of the counts. That error is shown as the **noise floor**: no model can go below it.

### Models

| Model | Kind | How it predicts | Tuned (5-fold cross-validation) |
|---|---|---|---|
| Persistence | **baseline** | The next 5 minutes will be like the last 5 minutes | nothing to tune |
| Ridge regression | single | A weighted sum of the features | penalty `alpha` = 10 |
| k-nearest neighbours | single | The average outcome of the most similar past situations | `k` = 80 |
| Regression tree | single | If-then splits on the features | depth 6, at least 100 samples per leaf |
| **Average** | ensemble | The mean of the three single models | nothing to tune |
| **Stacking** | ensemble | A linear meta-model that weights the three single models | weights learned (below) |
| Random forest | ensemble (reference) | 200 bagged regression trees | same leaf size as the tree |

The three single models were chosen to be **different kinds of model** (a global linear formula, a local look-up and a set of rules), so that their errors differ and combining them can help. The random forest is a different kind of ensemble (bagging many copies of one model) and is included only for comparison.

**Cross-validation by whole hours.** The folds are made of whole training hours (`GroupKFold`), so neighbouring minutes of the same hour, which are very similar, are never split between training and validation.

**Stacking without leakage.** The meta-model is fitted on *out-of-fold* predictions: each training hour is predicted by single models that never saw it. Its weights are constrained to be non-negative. Learned weights: **ridge 0.59, k-NN 0.36, tree 0.07**, intercept -41 veh/h. The stacking score below is cross-validated a second time, on the meta-model too, so it is not optimistic.

### Prediction results

| Predictor | Cross-validated MAE (training hours) | **TEST MAE** | TEST RMSE | TEST MAE against the true rate |
|---|---|---|---|---|
| Persistence (baseline) | 254.6 | 205.8 | 285.7 | 160.5 |
| Ridge regression | 242.9 | 205.3 | **276.9** | 156.0 |
| k-nearest neighbours | 246.2 | 211.8 | 293.8 | 164.0 |
| Regression tree | 250.1 | 213.9 | 297.3 | 164.2 |
| **Ensemble: average** | 242.6 | 205.8 | 284.4 | 155.2 |
| **Ensemble: stacking** | **241.7** | **201.5** | 278.2 | **150.8** |
| Random forest (reference) | 243.8 | 216.6 | 292.1 | 170.3 |
| Noise floor (knows the true rate) | | 111.6 | 141.7 | 0 |

All errors are in vehicles per hour, for demand between 1,200 and 3,200 veh/h. MAE is the mean absolute error and RMSE the root mean squared error, which punishes large misses more. The last column compares each forecast with the true demand rate instead of the noisy count, which shows how well the model estimates the underlying demand.

![Forecast error on the TEST hours](results/ens_prediction_mae.png)

- **Stacking is the most accurate predictor** on MAE, both in cross-validation and on TEST, and it estimates the true demand best. Its gain over the best single model (ridge) is small: 2 % on TEST MAE (201.5 against 205.3). On RMSE, ridge alone is slightly better (276.9 against 278.2).
- **Averaging did not help on TEST**: it equals the persistence baseline (205.8), because it gives the weaker k-NN and tree as much weight as ridge. Stacking learned to give the tree almost no weight. This is the reason to learn the weights.
- **The random forest beat its single tree in cross-validation (243.8 against 250.1) but not on TEST** (216.6 against 213.9). The TEST hours are few (six), and per-scenario errors vary a lot, so differences of a few veh/h are not reliable.
- **The baseline is hard to beat.** Every model is far above the noise floor (about 200 against 112), and persistence is within 2 % of the best. Part of the error cannot be removed: when the demand changes, no model knows until it has seen a few minutes of the new level. Per scenario (`results/ens_prediction_by_scenario.csv`), persistence is in fact the best on the two steady extremes (`low` and `high`), where the learned models are pulled towards the typical training levels. The learned models win when demand changes (`rush`, `shifting`, `ew_heavy`).

### Using the forecast to control the signals

The forecast-switched controller (`traffic/hybrid.py`) runs the **GP rule** by default and switches to the **GA plan** while the forecast says the next 5 minutes will be heavy:

```
every minute:  forecast = stacking ensemble(arrival counts so far)
               use the GA plan  if forecast >= 2,600 veh/h,  otherwise the GP rule
```

- The **ensemble that drives it is chosen by cross-validated error on the training hours** (stacking 241.7 against averaging 242.6), never by TEST.
- All the GP controller's safety rules stay in force, and a change of mode takes effect only where the current green may end, so no green is ever cut below 5 s.
- Two checks confirm the controller does what it should: with the threshold set to infinity it gives exactly the GP's results, and with the threshold at 0 it gives the GA plan's results (on `high` 22.05 s against 21.88 s; the small difference is because it starts with one minute of GP before the first forecast).

**The threshold is chosen on the TRAIN scenarios** (10 values from 1,600 to 3,400 veh/h, 30 simulations):

![Choosing the threshold](results/ens_threshold.png)

Below about 2,200 veh/h the controller uses the GA plan even at medium traffic, where the GP rule is better. Above 3,000 it never switches, because the training scenarios never get that heavy. In between it beats both components. 2,600 veh/h had the lowest training cost (18.81, against 21.19 for the GP rule alone and 22.99 for the GA plan alone).

### Control results

**Held-out TEST scenarios: average wait per vehicle (s)**

| Scenario | Fixed-time baseline | GA plan | GP rule | **Forecast-switched GP/GA** | SUMO actuated (reference) | GA plan in use |
|---|---|---|---|---|---|---|
| low | 21.6 | 13.3 | 6.0 | **6.0** | 9.9 | 0 % |
| medium | 23.6 | 14.0 | 11.3 | **11.3** | 13.2 | 0 % |
| high | 32.4 | 21.9 | 36.4 | **22.1** | 21.4 | 98 % |
| ew_heavy | 26.8 | 15.9 | 10.8 | **10.8** | 12.5 | 0 % |
| shifting | 25.7 | 16.7 | 10.1 | **10.1** | 11.9 | 0 % |
| rush | 35.0 | 18.3 | 26.2 | **15.8** | 17.7 | 33 % |
| **mean** | **27.5** | **16.7** | **16.8** | **12.7** | **14.4** | |

Mean over the six TEST scenarios, other metrics:

| | Fixed-time | GA plan | GP rule | **Forecast-switched** | SUMO actuated |
|---|---|---|---|---|---|
| Average queue (vehicles per approach) | 4.18 | 2.56 | 2.86 | **2.07** | 2.27 |
| Longest queue (vehicles) | 21.0 | 16.2 | 16.3 | **14.2** | 16.0 |
| Travel time (s) | 111.6 | 100.8 | 102.8 | **96.9** | 98.0 |
| Throughput (veh/h) | 2,096 | 2,098 | 2,095 | 2,099 | 2,098 |
| Unfinished vehicles | 0 | 0 | 0 | 0 | 0 |

![Average waiting time on the TEST scenarios](results/ens_vs_others.png)

**The combination is the best controller in this project**: mean wait 12.7 s, 24 % less than either of its components (GA 16.7 s, GP 16.8 s), 12 % less than SUMO's actuated control (14.4 s) and 54 % less than the untuned baseline. It also has the shortest queues and travel times. In each scenario it behaves like the better of its two components, and on `rush` it beats both (15.8 s against 18.3 and 26.2), because it uses each for the part of the hour it is good at. On `high` it is 0.2 s behind the GA plan alone and 0.7 s behind actuated control. Throughput is the same for every method, because all of them serve all the traffic that arrives.

![Forecasts and modes on the TEST scenarios](results/ens_forecasts.png)

The forecast stays below the threshold in the four light-to-medium scenarios, so the controller is pure GP there. It is above the threshold almost all of the `high` hour, and on `rush` it switches to the GA plan for the peak (about minutes 22 to 42).

**Does a better forecast give better control?** The same controller, with the same threshold, was run with every forecaster:

| Forecaster driving the switch | Mean TEST wait (s) | `rush` | `high` |
|---|---|---|---|
| k-nearest neighbours | 12.63 | 15.6 | 21.9 |
| Persistence | 12.65 | 15.6 | 22.0 |
| **Stacking ensemble (deployed)** | 12.68 | 15.8 | 22.1 |
| Averaging ensemble | 12.68 | 15.8 | 22.1 |
| Ridge regression | 12.68 | 15.8 | 22.1 |
| Random forest | 12.82 | 16.6 | 22.1 |
| Regression tree | 12.85 | 16.8 | 22.1 |
| Oracle: the true future demand rate | 13.10 | 17.6 | 22.7 |

Hardly at all. The other four scenarios give identical results for every forecaster, so all the differences come from `rush` and `high`. The decision is coarse (heavy or not), and every forecaster gets it mostly right. Surprisingly, **the oracle, which knows the true demand of the next 5 minutes, is the worst**. It switches back to the GP rule as soon as the demand of the next 5 minutes falls below the threshold: about 3 minutes earlier than the stacking forecaster at the end of the `rush` peak, and in the last 4 minutes of `high`. The likely reason it does worse is that the queues built up during the peak are still there, and the GP rule handles long queues badly (Part 3). The real forecasters only see the drop a few minutes later, so they keep the GA plan until the queues have cleared. What the switch really needs to know is *how congested the junction is*, which lags behind the demand. A demand forecast is a good proxy for it while demand rises, and a late one happens to be a better proxy when demand falls. This explanation was not tested separately; it was found from the results, not planned. A version that also looks at the current queues could do this on purpose.

**Computational cost.** Building the data and tuning and fitting all the predictors takes about 5 s. Choosing the threshold took 30 simulations, and the whole experiment, including all the TEST comparisons, 111 simulations and about 45 s on 6 worker processes.

### Limitations

- **The ensemble's advantage in prediction is small** (2 % over the best single model on TEST MAE, and none on RMSE). With six TEST hours, differences of this size are within the scatter between scenarios.
- **The gain in control comes from the switching idea, more than from the quality of the forecast.** Even persistence drives the switch about as well as the ensemble. The ensemble is the most accurate forecaster, but this decision does not need much accuracy.
- **The threshold was learned from three training scenarios**, only one of which (`train_rush`) is ever heavy. The training cost is almost flat between 2,400 and 2,600 veh/h (18.89 and 18.81). A junction with different capacity would need a new threshold.
- **TEST `high` (3,200 veh/h) is heavier than any training scenario** (the training maximum is 3,000). The controller still made the right choice there, because the forecast is far above the threshold.

## Part 5: Final evaluation

All five controllers are compared on the same traffic, exactly as Parts 1-4 left them. **Nothing is trained or tuned in this part.** The code is `run_evaluation.py` (about 1.5 minutes); the console output is in `results/eval_run.log`.

| Key | Method | From |
|---|---|---|
| `fixed-time` | Untuned fixed plan, 30/10/30/10 s | Part 1 (baseline) |
| `ga-fixed-time` | Fixed plan found by the GA, 12/7/11/7 s | Part 2 |
| `gp-adaptive` | Evolved rule `min(0, Q - 3.55)` | Part 3 |
| `hybrid` | GP rule, switched to the GA plan when the stacking ensemble forecasts at least 2,600 veh/h | Part 4 |
| `sumo-actuated` | SUMO's built-in gap-based actuated control | reference |

Three experiments, all on traffic that no method was trained or tuned on:

1. **The six TEST scenarios**, with every metric.
2. **Seed check:** the six TEST demand patterns again with 5 new random seeds each (30 more hours, seeds 200-254). Six hours is a small test, and one random draw of arrivals could favour one method by luck.
3. **Load sweep:** steady, equal demand from 200 to 900 veh/h per approach (800 to 3,600 in total), with 3 seeds per level (seeds 300-372). It shows how each method behaves as the junction fills up, including loads heavier than anything in training.

The prediction side of the comparison (the ensembles against their single models on the same TEST hours) is in Part 4, *Prediction results*.

### 1. TEST scenarios

**Mean over the six TEST scenarios**

| Method | Avg wait (s) | Travel time (s) | Avg queue (veh) | Longest queue (veh) | Throughput (veh/h) | Unfinished | Cost |
|---|---|---|---|---|---|---|---|
| Fixed-time baseline | 27.52 | 111.6 | 4.18 | 21.0 | 2,096 | 0 | 38.02 |
| GA plan | 16.67 | 100.8 | 2.56 | 16.2 | 2,098 | 0 | 24.76 |
| GP rule | 16.80 | 102.8 | 2.86 | 16.3 | 2,095 | 0 | 24.96 |
| **Forecast-switched GP/GA** | **12.68** | **96.9** | **2.07** | **14.2** | 2,099 | 0 | **19.76** |
| SUMO actuated (reference) | 14.44 | 98.0 | 2.27 | 16.0 | 2,098 | 0 | 22.44 |

The **cost** is the GA/GP objective: average wait + 0.5 × longest queue + 1000 × share of vehicles unfinished. Every method serves all the traffic (same throughput, nothing left unfinished), so the methods differ in **how long vehicles wait**, not in how many get through. Per-scenario values are in `results/eval_test.csv`. The lowest wait per scenario comes from the GP rule on `low`, `medium`, `ew_heavy` and `shifting` (the forecast-switched controller ties it there, because it runs the GP rule), from SUMO actuated on `high`, and from the forecast-switched controller on `rush`.

![All metrics on the TEST scenarios](results/eval_metrics.png)

![Stopped vehicles over time, all methods](results/eval_queues.png)

### 2. Seed check: the same patterns with new random arrivals

**Average wait (s), mean (standard deviation) over 5 new seeds per pattern**

| Pattern | Fixed-time | GA plan | GP rule | **Forecast-switched** | SUMO actuated |
|---|---|---|---|---|---|
| low | 22.1 (0.4) | 13.1 (0.4) | 6.4 (0.2) | **6.4** (0.2) | 9.8 (0.2) |
| medium | 24.7 (0.2) | 14.3 (0.3) | 11.6 (0.7) | **11.7** (0.8) | 12.8 (0.5) |
| high | 39.1 (5.8) | 21.6 (1.6) | 37.5 (2.9) | **21.9** (1.6) | 21.5 (1.1) |
| ew_heavy | 28.2 (3.1) | 17.1 (1.6) | 11.8 (2.0) | **11.8** (2.0) | 12.6 (0.4) |
| shifting | 26.9 (1.2) | 15.9 (0.5) | 10.1 (0.5) | **10.1** (0.5) | 12.2 (0.4) |
| rush | 30.2 (5.5) | 18.0 (1.2) | 23.2 (2.5) | **15.6** (1.3) | 16.2 (1.0) |
| **all 30 hours** | 28.55 | 16.66 | 16.77 | **12.93** | 14.20 |

![TEST patterns with new seeds](results/eval_seeds.png)

The ranking is the same as on the original TEST hours: forecast-switched first (12.9 s), then SUMO actuated (14.2), then the GA plan and the GP rule, which tie on average (16.7 and 16.8) for opposite reasons, then the baseline.

**Hour by hour.** For each of the 30 hours, is the forecast-switched controller better or worse than each other method? The sign test asks how likely so lopsided a split would be if the two methods were really equally good (ties are left out).

| Forecast-switched against | Better | Tied | Worse | Mean difference (s) | Sign test p |
|---|---|---|---|---|---|
| Fixed-time baseline | 30 | 0 | 0 | -15.6 | < 0.0001 |
| GA plan | 26 | 0 | 4 | -3.7 | 0.0001 |
| GP rule | 10 | 18 | 2 | -3.8 | 0.04 |
| SUMO actuated | 25 | 0 | 5 | -1.3 | 0.0003 |

- Against the **GP rule**, 18 hours are exact ties: the forecast never reached the threshold, so the two controllers did exactly the same thing. All 10 wins are the `high` and `rush` hours, by 4.9 to 17.3 s. The 2 losses are a `medium` and a `shifting` hour where a noisy forecast briefly crossed the threshold, and they cost 0.39 s and 0.13 s.
- Against **SUMO actuated**, 4 of the 5 losses are `high` and `rush` hours (by 0.3 to 1.6 s): at heavy load the switched controller runs the GA's fixed plan, and actuated control is slightly better there. The fifth is an `ew_heavy` hour (by 2.0 s), where the GP rule itself was behind.
- Against the **GA plan**, the 4 losses are `high` hours (by 0.1 to 1.2 s), where the switched controller runs the GA plan for almost the whole hour, so the two differ only slightly.
- The **GA plan and the GP rule** split the hours: the GP rule is better in 20 of 30, but loses the other 10 by much more. This is the complementarity the forecast-switched controller uses.

### 3. Load sweep: how each method copes as the junction fills up

**Average wait (s), mean over 3 seeds**

| Total demand (veh/h) | Fixed-time | GA plan | GP rule | **Forecast-switched** | SUMO actuated |
|---|---|---|---|---|---|
| 800 | 22.2 | 12.9 | 5.2 | **5.2** | 9.3 |
| 1,200 | 23.4 | 13.1 | 6.3 | **6.3** | 10.0 |
| 1,600 | 23.3 | 13.3 | 7.7 | **7.7** | 11.0 |
| 2,000 | 24.8 | 14.3 | 10.2 | **10.2** | 12.5 |
| 2,400 | 25.8 | 16.0 | 15.8 | 15.1 | **14.4** |
| 2,800 | 29.7 | 17.4 | 28.5 | **17.3** | 17.9 |
| 3,200 | 37.1 | 22.6 | 38.3 | **21.9** | 23.0 |
| 3,600 | 57.7 | 42.7 | 48.4 | 41.0 | **29.4** |

![Load sweep](results/eval_load_sweep.png)

(The GP and forecast-switched lines lie on top of each other up to 2,000 veh/h, where the switched controller runs the GP rule. The shaded bands show the range over the 3 seeds.)

- **Light to medium traffic (up to 2,000 veh/h):** the GP rule is clearly the best: 29-60 % less wait than the GA plan and 18-44 % less than actuated control.
- **The GP rule and the GA plan cross at about 2,400 veh/h.** Above that the GP rule degrades fast (Part 3: its greens are too short). The threshold of 2,600 veh/h, chosen on the training scenarios in Part 4, sits just above this crossing.
- **The forecast-switched controller follows the better of the two up to 3,200 veh/h**, and is the best or within 0.7 s of the best at every load up to there.
- **Near capacity (3,600 veh/h), SUMO actuated is far better** (29.4 s against 41.0 for the switched controller and 42.7 for the GA plan). This load is heavier than anything in training (the maximum was 3,000), and the evolved methods were never shaped for it. The GA's short 49 s cycle spends 12 s of every cycle in yellow, which is affordable at medium load but costly near capacity; actuated control can stretch greens to 45 s and loses less time to switching. Part 2 suspected this ("at demand much closer to the junction's capacity a cycle as short as 49 s might not keep up"); this confirms it. No method left vehicles unfinished at any load.

### 4. Computational cost

| Part | Fitness calls | Distinct candidates simulated | SUMO simulations | CPU time (min) | Wall time on 6 workers (min) |
|---|---|---|---|---|---|
| GA, 3 runs | 1,440 | 1,143 | 3,429 | 125 | 22 |
| GA random-search check, 3 runs | 1,143 | 1,143 | 3,429 | 228 | 40 |
| GP, 3 runs | 2,400 | 1,616 | 4,848 | 132 | 23 |
| GP random-programs check, 1 run | 600 | 541 | 1,623 | 50 | 9 |
| Ensemble: data, tuning and fitting of all predictors | | | 0 | | 0.1 |
| Ensemble: threshold choice and TEST comparison | | | 111 | | 0.7 |
| Final evaluation (this part) | | | 300 | 7 | 1.2 |

Simulation counts are exact; the times depend on the PC and on what else it was doing (see Part 2). One simulated hour takes about 1-1.4 s of wall time per worker for every controller; the forecast-switched controller is the slowest (1.41 s against 1.26 s for the GP rule), because it counts arrivals and makes a forecast every minute. The GA and GP each cost a few thousand simulations, which is about 20 minutes on 6 cores with libsumo.

### What was learned

- **GA (tuning numbers).** Re-timing a fixed plan cut the average wait by 39 % on unseen traffic, more than random search with the same budget (Part 2). It cannot react to traffic, so it falls behind adaptive control when demand is unbalanced or changing, and its short cycle struggles near capacity.
- **GP (evolving a rule).** A 5-node rule, readable in one sentence, was the best controller tested at light and medium load, better than SUMO's actuated control. It was also brittle: it ends greens as soon as a queue starts moving, so at heavy load it switches too often and breaks down. With this function set, random programs found rules almost as good, so the GP's main contribution was a **small, readable** rule rather than a much better one (Part 3).
- **Ensemble (prediction).** Stacking three different models gave the most accurate forecast, but only by about 2 % over the best single model and the simple persistence baseline, because arrivals are random and demand changes cannot be seen in advance. Averaging did not help; learning the weights did.
- **Combining them** was the largest single gain of the project. Using the forecast to run each method where it is strong gave the best controller overall (12.7 s on TEST, 12.9 s over 30 more hours, 12 % less than actuated control), consistently, hour by hour. The decision needed only a rough forecast: even persistence or a late forecast was enough, and a perfect demand forecast was not better, because what matters is congestion, which lags demand (Part 4).

### Limitations of the whole study

- **One simulated junction**, with synthetic demand, one vehicle type and SUMO's default driver model. Results may differ for real traffic, other geometries or a network of junctions, where coordination between signals matters.
- **Six TEST scenarios plus 30 re-seeded hours and a load sweep.** Patterns very different from these (for example a single very heavy approach) were not tested.
- **The objective weights** (0.5 for the longest queue, 1000 for unfinished vehicles) were chosen by judgement, not tuned. Different weights could favour different methods.
- **Near capacity, the evolved methods fall clearly behind actuated control.** Including heavier scenarios in training, or giving the GP rule information about how long a queue has been moving, are obvious next steps.
- **The threshold** for switching was learned from three training scenarios, and it depends on the junction's capacity.

## Reproducibility

- Each scenario's seed fixes both the vehicle arrivals and SUMO's driver randomness (`--seed`), so running a method on a scenario twice gives the same numbers.
- The TEST scenarios are never used to train, tune or evolve anything.
- All parameters live in code: network and phases in `traffic/network.py`, scenarios in `traffic/scenarios.py`, metrics in `traffic/simulation.py`.
- Seeds used, none shared between sets: TRAIN scenarios 1-3; TEST scenarios 101-106; seed check 200-254; load sweep 300-372; prediction training hours 2000-2119; GA and GP runs 0-2; random-search and random-programs checks 1000-1002. The prediction models use fixed `random_state` values and deterministic cross-validation folds.
- Every experiment was run at least twice (directly or from its saved runs) and gave identical numbers.

## References

1. P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner and E. Wießner, "Microscopic Traffic Simulation using SUMO," *IEEE Intelligent Transportation Systems Conference (ITSC)*, 2018.
2. S. Krauß, *Microscopic Modeling of Traffic Flow: Investigation of Collision Free Vehicle Dynamics*, PhD thesis, University of Cologne / DLR, 1998. (SUMO's default car-following model.)
3. SUMO documentation, "TraCI" and "Libsumo": https://sumo.dlr.de/docs/TraCI.html, https://sumo.dlr.de/docs/Libsumo.html
4. SUMO documentation, "Traffic Lights: actuated traffic lights": https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html
5. J. R. Koza, *Genetic Programming: On the Programming of Computers by Means of Natural Selection*, MIT Press, 1992. (Ramped half-and-half initialisation, subtree crossover with 90 % function-node choice.)
6. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, 12, pp. 2825-2830, 2011. (Ridge, k-NN, regression tree, random forest, cross-validation.)
7. D. H. Wolpert, "Stacked generalization," *Neural Networks*, 5(2), pp. 241-259, 1992.
8. L. Breiman, "Stacked regressions," *Machine Learning*, 24(1), pp. 49-64, 1996. (Stacking with non-negative weights fitted on cross-validated predictions.)
9. L. Breiman, "Random forests," *Machine Learning*, 45(1), pp. 5-32, 2001.

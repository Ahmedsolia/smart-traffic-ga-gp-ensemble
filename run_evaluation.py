"""Part 5: final evaluation of every control method on the same traffic.

Nothing is trained or tuned here. The five controllers are taken as Parts 1-4 left them:
    fixed-time     untuned baseline plan (Part 1)
    ga-fixed-time  plan found by the GA (Part 2, results/ga_best.json)
    gp-adaptive    rule evolved by the GP (Part 3, results/gp_best.json)
    hybrid         GP rule / GA plan switched by the stacking forecast (Part 4, results/ens_best.json)
    sumo-actuated  SUMO's built-in actuated control (reference)

Three experiments, all on traffic that no method was trained or tuned on:
1. The six TEST scenarios: every metric, and queues over time.
2. Seed check: the six TEST demand patterns again with 5 new random seeds each
   (30 more hours), to see whether the ranking holds beyond one draw of the arrivals.
3. Load sweep: steady demand from 200 to 900 veh/h per approach (800 to 3,600 in total),
   3 seeds per level, to show how each method behaves as the junction fills up.
It also collects the computational cost of every part into one table.

Usage: .venv\\Scripts\\python run_evaluation.py   (a few minutes with 6 workers)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import stats

from run_gp import load_ga_plan
from traffic import config, objective, plotting, prediction, scenarios
from traffic.controllers import Actuated, FixedTime
from traffic.gp import GPController, Node
from traffic.hybrid import ForecastSwitchController
from traffic.runner import Runner
from traffic.scenarios import Scenario, constant

METHODS = ["fixed-time", "ga-fixed-time", "gp-adaptive", "hybrid", "sumo-actuated"]
METRICS = ["avg_wait_s", "avg_travel_time_s", "avg_queue_veh", "max_queue_veh", "throughput_vph", "unfinished", "cost"]
SEED_REPEATS = 5
LOAD_LEVELS = list(range(200, 901, 100))  # veh/h per approach
LOAD_SEEDS = 3


def build_controllers(log=print):
    out = config.RESULTS_DIR
    ga_greens = load_ga_plan()
    gp_best = json.loads((out / "gp_best.json").read_text())
    ens = json.loads((out / "ens_best.json").read_text())
    tree = Node.from_obj(gp_best["tree"])
    log("Refitting the Part 4 forecasters (deterministic, about 5 s):")
    predictors, _ = prediction.fit_all(prediction.dataset(prediction.PRED_TRAIN), log=lambda *_: None)
    log(f"  GA plan {ga_greens}; GP rule {gp_best['simplified']}; "
        f"switch on {ens['deployed_forecaster']} forecast >= {ens['threshold_vph']} veh/h")
    return [
        FixedTime(),
        FixedTime(ga_greens, name="ga-fixed-time"),
        GPController(tree),
        ForecastSwitchController(tree, ga_greens, predictors[ens["deployed_forecaster"]], ens["threshold_vph"],
                                 name="hybrid"),
        Actuated(),
    ]


def run(runner, controllers, scenario_list, **kw):
    df = pd.DataFrame(runner.run_many([(c, s) for c in controllers for s in scenario_list], **kw))
    df["cost"] = [objective.scenario_cost(m) for m in df.to_dict("records")]
    return df


def cost_table():
    """Simulations and time spent by each part, from the files the earlier parts saved."""
    out = config.RESULTS_DIR
    rows = []
    ga = pd.read_csv(out / "ga_cost.csv")
    gp = pd.read_csv(out / "gp_cost.csv")
    for label, df in (("GA (3 runs)", ga[ga.method == "ga"]), ("GA random-search check (3 runs)", ga[ga.method == "random-search"]),
                      ("GP (3 runs)", gp[gp.method == "gp"]), ("GP random-programs check (1 run)", gp[gp.method == "random-programs"])):
        rows.append({"part": label, "fitness_calls": int(df["fitness_calls"].sum()),
                     "distinct_candidates": int(df.filter(like="distinct").sum().sum()),
                     "simulations": int(df["simulations"].sum()),
                     "cpu_minutes": df["sim_cpu_seconds"].sum() / 60, "wall_minutes": df["wall_seconds"].sum() / 60})
    ens = json.loads((out / "ens_best.json").read_text())
    rows.append({"part": "Ensemble: fit predictors", "fitness_calls": np.nan, "distinct_candidates": np.nan,
                 "simulations": 0, "cpu_minutes": np.nan, "wall_minutes": ens["fit_seconds"] / 60})
    rows.append({"part": "Ensemble: threshold choice and TEST runs", "fitness_calls": np.nan, "distinct_candidates": np.nan,
                 "simulations": ens["simulations"], "cpu_minutes": np.nan, "wall_minutes": np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    t_start = time.perf_counter()
    pd.set_option("display.width", 220)
    out = config.RESULTS_DIR
    controllers = build_controllers()

    seed_sets = [Scenario(f"{s.name}_seed{200 + 10 * j + r}", seed=200 + 10 * j + r, profile=s.profile, turning=s.turning)
                 for j, s in enumerate(scenarios.TEST) for r in range(SEED_REPEATS)]
    load_sets = [Scenario(f"load{v}_seed{300 + 10 * i + r}", seed=300 + 10 * i + r, profile=constant(v))
                 for i, v in enumerate(LOAD_LEVELS) for r in range(LOAD_SEEDS)]

    with Runner(args.workers) as runner:
        t0 = time.perf_counter()
        test = run(runner, controllers, scenarios.TEST, record=True)
        seeds = run(runner, controllers, seed_sets)
        load = run(runner, controllers, load_sets)
        sims, sim_seconds, wall = runner.simulations, runner.sim_seconds, time.perf_counter() - t0

    # ---- 1. TEST scenarios ------------------------------------------------------------------
    order = [s.name for s in scenarios.TEST]
    means = test.groupby("controller")[METRICS].mean().loc[METHODS]
    print("\n1. TEST scenarios, mean over the six hours")
    print(means.round(2).to_string())
    for metric in ("avg_wait_s", "avg_queue_veh", "max_queue_veh", "avg_travel_time_s"):
        print(f"\n{metric} per TEST scenario")
        print(test.pivot(index="scenario", columns="controller", values=metric).loc[order, METHODS].round(1).to_string())
    best = test.loc[test.groupby("scenario")["avg_wait_s"].idxmin(), ["scenario", "controller"]].set_index("scenario").loc[order]
    print("\nLowest wait per TEST scenario:", best["controller"].to_dict())

    # ---- 2. seed check -----------------------------------------------------------------------
    seeds["pattern"] = seeds["scenario"].str.rsplit("_seed", n=1).str[0]
    pat = seeds.pivot_table(index="pattern", columns="controller", values="avg_wait_s", aggfunc="mean").loc[order, METHODS]
    sd = seeds.pivot_table(index="pattern", columns="controller", values="avg_wait_s", aggfunc="std").loc[order, METHODS]
    print(f"\n2. Seed check: TEST patterns with {SEED_REPEATS} new seeds each, average wait mean (sd)")
    print((pat.round(1).astype(str) + " (" + sd.round(1).astype(str) + ")").to_string())
    overall = seeds.groupby("controller")["avg_wait_s"].agg(["mean", "std"]).loc[METHODS]
    print("\nOver all", len(seed_sets), "hours:")
    print(overall.round(2).to_string())
    wide = seeds.pivot(index="scenario", columns="controller", values="avg_wait_s")
    paired = []
    for other in METHODS:
        if other == "hybrid":
            continue
        diff = wide["hybrid"] - wide[other]
        wins = int((diff < 0).sum())
        paired.append({"against": other, "hybrid_better_hours": wins, "tied_hours": int((diff == 0).sum()),
                       "hybrid_worse_hours": int((diff > 0).sum()), "hours": len(diff),
                       "mean_difference_s": diff.mean(),
                       "sign_test_p": stats.binomtest(wins, int((diff != 0).sum())).pvalue if (diff != 0).any() else 1.0})
    paired = pd.DataFrame(paired)
    print("\nForecast-switched controller against each other method, hour by hour (30 hours):")
    print(paired.round(4).to_string(index=False))
    gp_vs_ga = wide["gp-adaptive"] - wide["ga-fixed-time"]
    print(f"GP rule better than GA plan in {(gp_vs_ga < 0).sum()} of {len(gp_vs_ga)} hours")

    # ---- 3. load sweep --------------------------------------------------------------------------
    load["demand"] = load["scenario"].str.extract(r"load(\d+)_")[0].astype(int) * 4
    sweep = load.groupby(["demand", "controller"])["avg_wait_s"].agg(["mean", "min", "max"]).reset_index()
    print("\n3. Load sweep: average wait (s), mean over seeds")
    print(sweep.pivot(index="demand", columns="controller", values="mean")[METHODS].round(1).to_string())
    unfinished = load.groupby(["demand", "controller"])["unfinished"].max().unstack()[METHODS]
    if unfinished.values.sum():
        print("\nVehicles left unfinished (max over seeds):")
        print(unfinished.to_string())

    # ---- cost -----------------------------------------------------------------------------------
    costs = cost_table()
    print("\nComputational cost of each part")
    print(costs.round(1).to_string(index=False))
    per_run = test.groupby("controller")["wall_time_s"].mean().loc[METHODS]
    print("\nWall time of one TEST simulation (s, mean, while 6 ran in parallel):", per_run.round(2).to_dict())
    print(f"This evaluation: {sims} simulations, {sim_seconds / 60:.1f} CPU-minutes, {wall / 60:.1f} min wall time")

    # ---- outputs --------------------------------------------------------------------------------
    test.drop(columns=["timeseries"]).to_csv(out / "eval_test.csv", index=False)
    seeds.to_csv(out / "eval_seeds.csv", index=False)
    paired.to_csv(out / "eval_paired.csv", index=False)
    load.to_csv(out / "eval_load.csv", index=False)
    costs.to_csv(out / "eval_cost.csv", index=False)
    series = {(r["controller"], r["scenario"]): r["timeseries"] for r in test.to_dict("records")}
    plotting.plot_queue_timelines(series, scenarios.TEST, out / "eval_queues.png")
    plotting.plot_metric_panels(means, METHODS, [("avg_wait_s", "Average wait (s)"),
                                                 ("avg_travel_time_s", "Travel time (s)"),
                                                 ("avg_queue_veh", "Average queue (veh)"),
                                                 ("max_queue_veh", "Longest queue (veh)")],
                                out / "eval_metrics.png", "All methods on the six TEST scenarios (mean)")
    plotting.plot_method_bars(pat, order, METHODS, "Average wait per vehicle (s)", out / "eval_seeds.png",
                              f"TEST demand patterns, mean of {SEED_REPEATS} new seeds")
    plotting.plot_load_sweep(sweep, METHODS, out / "eval_load_sweep.png",
                             "Average wait as the junction fills up (steady demand, 3 seeds)")
    print(f"\nTotal time {time.perf_counter() - t_start:.0f} s. Saved to {out}")


if __name__ == "__main__":
    main()

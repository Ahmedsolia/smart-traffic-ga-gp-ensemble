"""Part 2 - GA experiment.

1. Runs the GA several times (different seeds) on the TRAIN scenarios only.
2. Runs random search with the same number of distinct plans, as a sanity check.
3. Takes the plan with the best TRAIN fitness and evaluates it on the held-out TEST scenarios,
   next to the fixed-time baseline and SUMO's actuated reference.

Writes to results/:
    ga_history.csv      per generation: best / mean / worst fitness, distinct plans so far
    ga_cost.csv         fitness calls, distinct plans, simulations and time of every run
    ga_best.json        the chosen plan and the settings used
    ga_test.csv         GA plan and baselines on the TEST scenarios (and TRAIN)
    ga_convergence.png, ga_vs_baseline.png

Run:  .venv\\Scripts\\python run_ga.py            (30-60 minutes with 6 workers)
      .venv\\Scripts\\python run_ga.py --quick    (tiny smoke test, under a minute)
"""
import argparse
import json
import time

import pandas as pd

from traffic import config, ga, objective, plotting, scenarios
from traffic.controllers import Actuated, FixedTime
from traffic.runner import Runner


def evaluate_controllers(runner, controllers, scenario_set, split):
    pairs = [(c, s) for c in controllers for s in scenario_set]
    df = pd.DataFrame(runner.run_many(pairs))
    df["cost"] = [objective.scenario_cost(m) for m in df.to_dict("records")]
    df.insert(0, "split", split)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="independent GA runs (seeds seed, seed+1, ...)")
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test; writes nothing")
    args = ap.parse_args()
    if args.quick:
        args.runs, args.pop, args.gens = 1, 6, 2

    config.RESULTS_DIR.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    ga_runs, rs_runs = [], []

    with Runner(args.workers) as runner:
        print(f"{runner.workers} worker processes; TRAIN = {[s.name for s in scenarios.TRAIN]}")
        baseline_train = evaluate_controllers(runner, [FixedTime()], scenarios.TRAIN, "train")
        baseline_cost = objective.fitness(baseline_train.to_dict("records"))
        print(f"Baseline plan {FixedTime().greens}: training cost {baseline_cost:.2f}")

        for r in range(args.runs):
            cfg = ga.GAConfig(pop_size=args.pop, generations=args.gens, seed=args.seed + r)
            print(f"\nGA run {r + 1}/{args.runs} (seed {cfg.seed})")
            # Each finished run is saved, so an interrupted experiment resumes where it stopped.
            # Runs are deterministic, so a saved run equals what rerunning it would give.
            ckpt = config.RESULTS_DIR / "ga_partial" / f"seed{cfg.seed}_pop{cfg.pop_size}_gen{cfg.generations}.json"
            if ckpt.exists() and not args.quick:
                saved = json.loads(ckpt.read_text())
                res, rs = saved["ga"], saved["rs"]
                for run in (res, rs):  # JSON turns tuples into lists
                    run["best_greens"] = tuple(run["best_greens"])
                    for h in run["history"]:
                        h["best_greens"] = tuple(h["best_greens"])
                print(f"  loaded from {ckpt.name}: {res['best_greens']} cost {res['best_fitness']:.2f}")
            else:
                res = ga.run_ga(ga.Evaluator(runner, scenarios.TRAIN), cfg, verbose=True)
                res["seed"] = cfg.seed
                print(f"  -> {res['best_greens']} cost {res['best_fitness']:.2f} | {res['distinct_plans']} distinct plans, "
                      f"{res['simulations']} simulations, {res['wall_seconds']:.0f} s")
                rs = ga.run_random_search(ga.Evaluator(runner, scenarios.TRAIN), res["distinct_plans"],
                                          args.pop, seed=1000 + cfg.seed)
                rs["seed"] = 1000 + cfg.seed
                print(f"  random search, same budget -> {rs['best_greens']} cost {rs['best_fitness']:.2f}")
                if not args.quick:
                    ckpt.parent.mkdir(exist_ok=True)
                    ckpt.write_text(json.dumps({"ga": res, "rs": rs}))
            ga_runs.append(res)
            rs_runs.append(rs)

        # The plan with the best TRAIN fitness: the choice never looks at the test scenarios.
        best = min(ga_runs, key=lambda r: r["best_fitness"])
        ga_plan = FixedTime(best["best_greens"], name="ga-fixed-time")
        print(f"\nChosen plan: {ga_plan}  (training cost {best['best_fitness']:.2f}, GA seed {best['seed']})")

        controllers = [FixedTime(), ga_plan, Actuated()]
        test = evaluate_controllers(runner, controllers, scenarios.TEST, "test")
        train = evaluate_controllers(runner, controllers, scenarios.TRAIN, "train")
        each_run = evaluate_controllers(
            runner, [FixedTime(r["best_greens"], name=f"ga-seed-{r['seed']}") for r in ga_runs], scenarios.TEST, "test")

    pd.set_option("display.width", 160)
    wait = test.pivot(index="scenario", columns="controller", values="avg_wait_s")
    order = [s.name for s in scenarios.TEST]
    print("\nAverage wait (s) on the held-out TEST scenarios")
    print(wait.loc[order, ["fixed-time", "ga-fixed-time", "sumo-actuated"]].round(1))
    mean_cost = test.groupby("controller")["cost"].mean()
    print("\nMean TEST cost:", mean_cost.round(2).to_dict())
    print("Mean TEST wait of each GA run's best plan:",
          each_run.groupby("controller")["avg_wait_s"].mean().round(2).to_dict())

    if args.quick:
        print("\n--quick: nothing written")
        return

    rows = []
    for kind, runs in (("ga", ga_runs), ("random-search", rs_runs)):
        for r in runs:
            rows += [{"method": kind, "seed": r["seed"], "generation": h["generation"], **{k: v for k, v in h.items() if k != "generation"}}
                     for h in r["history"]]
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "ga_history.csv", index=False)

    cost = pd.DataFrame([
        {"method": kind, "seed": r["seed"], "best_plan": str(r["best_greens"]), "best_train_cost": r["best_fitness"],
         **{k: r[k] for k in ("fitness_calls", "distinct_plans", "simulations", "sim_cpu_seconds", "wall_seconds")}}
        for kind, runs in (("ga", ga_runs), ("random-search", rs_runs)) for r in runs])
    cost.to_csv(config.RESULTS_DIR / "ga_cost.csv", index=False)
    pd.concat([test, train, each_run]).to_csv(config.RESULTS_DIR / "ga_test.csv", index=False)

    settings = {"ga": ga.GAConfig(pop_size=args.pop, generations=args.gens, seed=args.seed).__dict__,
                "green_range_s": [ga.MIN_GREEN, ga.MAX_GREEN], "yellow_s": 3,
                "queue_weight": objective.QUEUE_WEIGHT, "unfinished_weight": objective.UNFINISHED_WEIGHT,
                "runs": args.runs, "train_scenarios": [s.name for s in scenarios.TRAIN]}
    (config.RESULTS_DIR / "ga_best.json").write_text(json.dumps({
        "best_greens": best["best_greens"], "cycle_s": ga_plan.cycle, "train_cost": best["best_fitness"],
        "baseline_greens": FixedTime().greens, "baseline_train_cost": baseline_cost,
        "per_run_best": {str(r["seed"]): r["best_greens"] for r in ga_runs}, "settings": settings}, indent=2))

    plotting.plot_ga_convergence(ga_runs, rs_runs, baseline_cost, config.RESULTS_DIR / "ga_convergence.png")
    plotting.plot_method_bars(wait, order, ["fixed-time", "ga-fixed-time", "sumo-actuated"],
                              "Average wait per vehicle (s)", config.RESULTS_DIR / "ga_vs_baseline.png",
                              "Held-out TEST scenarios: average waiting time")
    print(f"\nTotal time {time.perf_counter() - t_start:.0f} s. Saved to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()

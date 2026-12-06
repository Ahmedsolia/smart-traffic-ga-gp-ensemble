"""Part 3 - GP experiment.

1. Evolves control programs several times (different seeds) on the TRAIN scenarios only.
2. Runs random programs with the same number of distinct programs, as a sanity check.
3. Takes the program with the best TRAIN fitness and evaluates it on the held-out TEST
   scenarios, next to the fixed-time baseline, the GA plan and SUMO's actuated reference.
4. Prints the program in readable form.

Each finished run is saved in results/gp_partial/, so an interrupted experiment resumes.

Writes to results/:
    gp_history.csv, gp_cost.csv, gp_test.csv, gp_best.json
    gp_convergence.png, gp_vs_others.png, gp_queues.png, gp_green_share.png

Run:  .venv\\Scripts\\python run_gp.py            (about 1 hour with 6 workers)
      .venv\\Scripts\\python run_gp.py --quick    (tiny smoke test; writes nothing)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from run_ga import evaluate_controllers
from traffic import config, gp, network, objective, plotting, scenarios, simulation
from traffic.controllers import Actuated, FixedTime
from traffic.gp import GPController, Node
from traffic.runner import Runner


def load_ga_plan():
    path = config.RESULTS_DIR / "ga_best.json"
    return tuple(json.loads(path.read_text())["best_greens"]) if path.exists() else None


def green_share_ns(trace, t_end, bin_s=300):
    """Share of green time given to the north-south phases (0 and 1) in each time bin."""
    intervals = []  # (start, end, phase): green is shown until the yellow begins
    for (start, phase), (nxt, _) in zip(trace, trace[1:] + [(t_end + network.YELLOW, None)]):
        intervals.append((start, nxt - network.YELLOW, phase))
    shares = []
    for lo in range(0, t_end, bin_s):
        ns = ew = 0.0
        for start, end, phase in intervals:
            overlap = max(0.0, min(end, lo + bin_s) - max(start, lo))
            if phase in (0, 1):
                ns += overlap
            else:
                ew += overlap
        shares.append(ns / (ns + ew) if ns + ew else 0.5)
    return shares


def fixed_plan_share_ns(greens):
    return (greens[0] + greens[1]) / sum(greens)


def demand_share_ns(sc, bin_s=300):
    """Share of the vehicles departing in each bin that arrive on the north-south road."""
    counts = np.zeros((2, sc.duration // bin_s + 1))
    for _, arm, _, t in sc.vehicles():
        counts[0 if arm in ("N", "S") else 1, t // bin_s] += 1
    total = counts.sum(axis=0)
    return [float(a / b) if b else 0.5 for a, b in zip(counts[0], total)][: sc.duration // bin_s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="independent GP runs (seeds seed, seed+1, ...)")
    ap.add_argument("--pop", type=int, default=50)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--rs-runs", type=int, default=1, help="random-program checks (for the first N GP runs)")
    ap.add_argument("--no-dedupe", action="store_true", help="allow identical programs in a population (first attempt)")
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test; writes nothing")
    args = ap.parse_args()
    if args.quick:
        args.runs, args.pop, args.gens = 1, 8, 2

    config.RESULTS_DIR.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    gp_runs, rs_runs = [], []
    ga_greens = load_ga_plan()

    with Runner(args.workers) as runner:
        print(f"{runner.workers} worker processes; TRAIN = {[s.name for s in scenarios.TRAIN]}")
        refs = {"fixed-time": FixedTime()}
        if ga_greens:
            refs["ga-fixed-time"] = FixedTime(ga_greens, name="ga-fixed-time")
        refs["sumo-actuated"] = Actuated()
        ref_cost = {}
        for key, ctrl in refs.items():
            ref_cost[key] = objective.fitness(evaluate_controllers(runner, [ctrl], scenarios.TRAIN, "train").to_dict("records"))
            print(f"{key:14s} {ctrl}: training cost {ref_cost[key]:.2f}")

        for r in range(args.runs):
            cfg = gp.GPConfig(pop_size=args.pop, generations=args.gens, seed=args.seed + r, dedupe=not args.no_dedupe)
            print(f"\nGP run {r + 1}/{args.runs} (seed {cfg.seed})")
            tag = "" if cfg.dedupe else "_nodedupe"
            ckpt = config.RESULTS_DIR / "gp_partial" / f"seed{cfg.seed}_pop{cfg.pop_size}_gen{cfg.generations}{tag}.json"
            if ckpt.exists() and not args.quick:
                saved = json.loads(ckpt.read_text())
                res, rs = saved["gp"], saved["rs"]
                print(f"  loaded from {ckpt.name}: cost {res['best_cost']:.2f}, {res['best_size']} nodes: {res['best_expr']}")
            else:
                res = gp.run_gp(gp.Evaluator(runner, scenarios.TRAIN), cfg, verbose=True)
                res["seed"] = cfg.seed
                print(f"  -> traffic cost {res['best_cost']:.2f}, {res['best_size']} nodes | {res['distinct_programs']} distinct programs, "
                      f"{res['simulations']} simulations ({res['aborted_simulations']} stopped early), {res['wall_seconds']:.0f} s")
                print(f"     {res['best_expr']}")
                rs = None
                if r < args.rs_runs:
                    rs = gp.run_random_programs(gp.Evaluator(runner, scenarios.TRAIN), res["distinct_programs"], args.pop, seed=1000 + cfg.seed)
                    rs["seed"] = 1000 + cfg.seed
                    print(f"  random programs, same budget -> traffic cost {rs['best_cost']:.2f}, {rs['best_size']} nodes")
                if not args.quick:
                    ckpt.parent.mkdir(exist_ok=True)
                    ckpt.write_text(json.dumps({"gp": res, "rs": rs}))
            gp_runs.append(res)
            if rs is not None:
                rs_runs.append(rs)

        # The program with the best TRAIN fitness: the choice never looks at the test scenarios.
        best = min(gp_runs, key=lambda r: r["best_fitness"])
        tree = Node.from_obj(best["best_tree"])
        simple = gp.fully_simplify(tree)
        print(f"\nChosen program (GP seed {best['seed']}, {tree.size()} nodes, training cost {best['best_cost']:.2f}):")
        print(f"  raw:        {tree}")
        print(f"  simplified: {simple}  ({simple.size()} nodes)")

        controllers = [FixedTime()]
        if ga_greens:
            controllers.append(FixedTime(ga_greens, name="ga-fixed-time"))
        controllers += [GPController(tree), Actuated()]
        test = evaluate_controllers(runner, controllers, scenarios.TEST, "test")
        train = evaluate_controllers(runner, controllers, scenarios.TRAIN, "train")
        each_run = evaluate_controllers(
            runner, [GPController(Node.from_obj(r["best_tree"]), name=f"gp-seed-{r['seed']}") for r in gp_runs],
            scenarios.TEST, "test")
        check = evaluate_controllers(runner, [GPController(simple, name="gp-simplified")], scenarios.TEST, "test")

    pd.set_option("display.width", 200)
    methods = [c.name for c in controllers]
    order = [s.name for s in scenarios.TEST]
    wait = test.pivot(index="scenario", columns="controller", values="avg_wait_s").loc[order, methods]
    print("\nAverage wait (s) on the held-out TEST scenarios")
    print(wait.round(1))
    print("\nMean TEST wait:", wait.mean().round(2).to_dict())
    print("Mean TEST cost:", test.groupby("controller")["cost"].mean().round(2).to_dict())
    print("Mean TEST wait of each GP run's best program:", each_run.groupby("controller")["avg_wait_s"].mean().round(2).to_dict())
    gap = (check.set_index("scenario")["avg_wait_s"] - test[test.controller == "gp-adaptive"].set_index("scenario")["avg_wait_s"]).abs().max()
    print(f"Simplified program vs original, largest difference in average wait: {gap:.3f} s")

    if args.quick:
        print("\n--quick: nothing written")
        return

    rows = []
    for kind, runs in (("gp", gp_runs), ("random-programs", rs_runs)):
        for r in runs:
            rows += [{"method": kind, "seed": r["seed"], **h} for h in r["history"]]
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "gp_history.csv", index=False)
    pd.DataFrame([
        {"method": kind, "seed": r["seed"], "best_expr": r["best_expr"], "best_size": r["best_size"],
         "best_train_cost": r["best_cost"], "best_train_fitness": r["best_fitness"],
         **{k: r[k] for k in ("fitness_calls", "distinct_programs", "simulations", "aborted_simulations",
                              "sim_cpu_seconds", "wall_seconds")}}
        for kind, runs in (("gp", gp_runs), ("random-programs", rs_runs)) for r in runs
    ]).to_csv(config.RESULTS_DIR / "gp_cost.csv", index=False)
    pd.concat([test, train, each_run, check]).to_csv(config.RESULTS_DIR / "gp_test.csv", index=False)

    settings = {"gp": gp.GPConfig(pop_size=args.pop, generations=args.gens, seed=args.seed, dedupe=not args.no_dedupe).__dict__,
                "min_green_s": gp.MIN_GREEN, "max_green_s": gp.MAX_GREEN, "max_red_s": gp.MAX_RED,
                "max_depth": gp.MAX_DEPTH, "max_size": gp.MAX_SIZE, "parsimony_per_node": gp.PARSIMONY,
                "abort_over": gp.ABORT_OVER, "abort_cost": objective.ABORT_COST,
                "terminals": list(gp.TERMINALS), "functions": list(gp.FUNCTIONS), "runs": args.runs,
                "train_scenarios": [s.name for s in scenarios.TRAIN]}
    (config.RESULTS_DIR / "gp_best.json").write_text(json.dumps({
        "program": str(tree), "simplified": str(simple), "size": tree.size(), "simplified_size": simple.size(),
        "tree": tree.to_obj(), "train_cost": best["best_cost"], "seed": best["seed"],
        "per_run_best": {str(r["seed"]): r["best_expr"] for r in gp_runs}, "settings": settings}, indent=2))

    # The fixed-time baseline (37.5) is far above every curve; it is reported in the table instead,
    # so the chart can zoom in on the range where the methods differ.
    plot_refs = {k: v for k, v in ref_cost.items() if k != "fixed-time"}
    plotting.plot_gp_convergence(gp_runs, rs_runs, plot_refs, config.RESULTS_DIR / "gp_convergence.png",
                                 ylim=(19, 27))
    plotting.plot_method_bars(wait, order, methods, "Average wait per vehicle (s)",
                              config.RESULTS_DIR / "gp_vs_others.png", "Held-out TEST scenarios: average waiting time")

    series = {}
    for ctrl in controllers:
        for sc in scenarios.TEST:
            series[(ctrl.name, sc.name)] = simulation.run(sc, ctrl, record=True)["timeseries"]
    plotting.plot_queue_timelines(series, scenarios.TEST, config.RESULTS_DIR / "gp_queues.png")

    shifting = scenarios.BY_NAME["shifting"]
    live = GPController(tree)
    simulation.run(shifting, live)
    bins = list(range(0, shifting.duration, 300))
    shares = {"gp-adaptive": green_share_ns(live.trace, shifting.duration)}
    if ga_greens:
        shares["ga-fixed-time"] = [fixed_plan_share_ns(ga_greens)] * len(bins)
    plotting.plot_green_share([b / 60 for b in bins], shares, demand_share_ns(shifting),
                              config.RESULTS_DIR / "gp_green_share.png",
                              "Green time given to the north-south road, shifting scenario")
    print(f"\nTotal time {time.perf_counter() - t_start:.0f} s. Saved to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()

"""Part 4: ensemble traffic prediction, and a controller that acts on the forecast.

1. Build the prediction data: 120 synthetic training hours (traffic.prediction.PRED_TRAIN)
   and the six TEST scenarios.
2. Tune and fit the predictors: a persistence baseline, three single models (ridge, k-NN,
   regression tree) and two ensembles of those three (averaging and stacking); a random
   forest (bagged trees) is added as a further reference.
3. Score all of them on the TEST hours (MAE, RMSE).
4. Use the ensemble with the best cross-validated error to drive the forecast-switched
   controller (traffic/hybrid.py), choose its threshold on the TRAIN scenarios, and compare
   it with the other controllers on the TEST scenarios. The same controller driven by each
   single model, by persistence and by the true demand rate (oracle) shows how much the
   quality of the forecast matters for the control.

Usage: .venv\\Scripts\\python run_ensemble.py   (about 2 minutes with 6 workers)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from run_ga import evaluate_controllers
from run_gp import load_ga_plan
from traffic import config, objective, plotting, prediction, scenarios, simulation
from traffic.controllers import Actuated, FixedTime
from traffic.gp import GPController, Node
from traffic.hybrid import ForecastSwitchController
from traffic.runner import Runner

THRESHOLDS = list(range(1600, 3401, 200))
KIND = {"persistence": "baseline", "ridge": "single", "knn": "single", "tree": "single",
        "average": "ensemble", "stacking": "ensemble", "random-forest": "ensemble"}
LABEL = {"persistence": "Persistence (baseline)", "ridge": "Ridge regression", "knn": "k-nearest neighbours",
         "tree": "Regression tree", "average": "Ensemble: average of the 3",
         "stacking": "Ensemble: stacking of the 3", "random-forest": "Random forest (bagged trees, reference)"}


def prediction_scores(predictors, test):
    rows, by_scenario = [], []
    for name, p in predictors.items():
        pred = p.predict(test["X"])
        err = pred - test["y"]
        rows.append({"predictor": name, "kind": KIND[name],
                     "mae": np.abs(err).mean(), "rmse": np.sqrt((err ** 2).mean()),
                     "mae_vs_true_rate": np.abs(pred - test["oracle"]).mean()})
        for sc in np.unique(test["scenario"]):
            m = test["scenario"] == sc
            by_scenario.append({"predictor": name, "scenario": sc, "mae": np.abs(err[m]).mean()})
    err = test["oracle"] - test["y"]
    rows.append({"predictor": "true-rate (noise floor)", "kind": "oracle", "mae": np.abs(err).mean(),
                 "rmse": np.sqrt((err ** 2).mean()), "mae_vs_true_rate": 0.0})
    return pd.DataFrame(rows), pd.DataFrame(by_scenario)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    t_start = time.perf_counter()
    pd.set_option("display.width", 200)

    # ---- 1-3: prediction --------------------------------------------------------------------
    t0 = time.perf_counter()
    train = prediction.dataset(prediction.PRED_TRAIN)
    test = prediction.dataset(scenarios.TEST)
    print(f"Prediction data: {len(train['y'])} training minutes from {len(prediction.PRED_TRAIN)} synthetic hours, "
          f"{len(test['y'])} test minutes from {len(scenarios.TEST)} TEST hours; {len(prediction.FEATURES)} features")
    print("Tuning and fitting (5-fold cross-validation by whole hours):")
    predictors, info = prediction.fit_all(train)
    fit_seconds = time.perf_counter() - t0

    scores, by_scenario = prediction_scores(predictors, test)
    scores["cv_mae"] = scores["predictor"].map(info["cv_mae"])
    print("\nPrediction error on the TEST hours (veh/h)")
    print(scores.round(1).to_string(index=False))
    per_sc = by_scenario.pivot(index="scenario", columns="predictor", values="mae").loc[[s.name for s in scenarios.TEST]]
    print("\nMAE per TEST scenario (veh/h)")
    print(per_sc[list(predictors)].round(0).to_string())

    # The deployed forecaster is chosen by cross-validated error on the training hours, never by TEST.
    deployed = min(("average", "stacking"), key=lambda k: info["cv_mae"][k])
    print(f"\nDeployed forecaster (lower CV MAE of the two ensembles): {deployed}")

    # ---- 4: control ---------------------------------------------------------------------------
    gp_best = json.loads((config.RESULTS_DIR / "gp_best.json").read_text())
    tree = Node.from_obj(gp_best["tree"])
    ga_greens = load_ga_plan()
    print(f"GP rule: {gp_best['simplified']}   GA plan: {ga_greens}")

    def hybrid(pred_name, threshold, name=None):
        return ForecastSwitchController(tree, ga_greens, predictors[pred_name], threshold,
                                        name=name or f"hybrid-{pred_name}")

    with Runner(args.workers) as runner:
        # choose the threshold on TRAIN
        cands = [hybrid(deployed, th, name=f"th-{th}") for th in THRESHOLDS]
        sweep = evaluate_controllers(runner, cands, scenarios.TRAIN, "train")
        refs = evaluate_controllers(runner, [GPController(tree), FixedTime(ga_greens, name="ga-fixed-time")],
                                    scenarios.TRAIN, "train")
        th_cost = [objective.fitness(sweep[sweep.controller == f"th-{th}"].to_dict("records")) for th in THRESHOLDS]
        ref_cost = {k: objective.fitness(refs[refs.controller == k].to_dict("records"))
                    for k in ("gp-adaptive", "ga-fixed-time")}
        best_i = int(np.argmin(th_cost))
        threshold = THRESHOLDS[best_i]
        print("\nTraining cost by threshold: " + ", ".join(f"{th}: {c:.2f}" for th, c in zip(THRESHOLDS, th_cost)))
        print(f"GP alone {ref_cost['gp-adaptive']:.2f}, GA plan alone {ref_cost['ga-fixed-time']:.2f}. "
              f"Chosen threshold {threshold} veh/h (training cost {th_cost[best_i]:.2f})")

        # TEST comparison
        controllers = [FixedTime(), FixedTime(ga_greens, name="ga-fixed-time"), GPController(tree), Actuated(),
                       hybrid(deployed, threshold, name="hybrid")]
        controllers += [hybrid(p, threshold) for p in predictors if p != deployed]
        pairs = [(c, s) for c in controllers for s in scenarios.TEST]
        pairs += [(ForecastSwitchController(tree, ga_greens, None, threshold, name="hybrid-oracle", oracle_scenario=s), s)
                  for s in scenarios.TEST]
        test_ctrl = pd.DataFrame(runner.run_many(pairs))
        test_ctrl["cost"] = [objective.scenario_cost(m) for m in test_ctrl.to_dict("records")]
        train_ctrl = evaluate_controllers(runner, [hybrid(deployed, threshold, name="hybrid")], scenarios.TRAIN, "train")
        sims = runner.simulations

    order = [s.name for s in scenarios.TEST]
    wait = test_ctrl.pivot(index="scenario", columns="controller", values="avg_wait_s").loc[order]
    main_methods = ["fixed-time", "ga-fixed-time", "gp-adaptive", "hybrid", "sumo-actuated"]
    print("\nAverage wait (s) on the held-out TEST scenarios")
    print(wait[main_methods].round(1).to_string())
    print("Mean:", wait[main_methods].mean().round(2).to_dict())
    others = [c for c in wait.columns if c.startswith("hybrid")]
    print("\nForecast-switched controller driven by each forecaster: mean TEST wait (s)")
    print(wait[others].mean().round(2).sort_values().to_string())
    metric_means = test_ctrl.groupby("controller")[["avg_wait_s", "avg_travel_time_s", "avg_queue_veh", "max_queue_veh",
                                                    "throughput_vph", "unfinished", "cost"]].mean()
    print("\nMean over TEST scenarios, all metrics")
    print(metric_means.loc[main_methods].round(2).to_string())
    print(f"Hybrid training cost: {objective.fitness(train_ctrl.to_dict('records')):.2f}")

    # forecasts and modes of the deployed controller, run here so its trace can be read
    panels, ga_share = [], {}
    for sc in scenarios.TEST:
        c = hybrid(deployed, threshold, name="hybrid")
        simulation.run(sc, c)
        counts = prediction.counts_per_minute(sc)
        fc = dict(c.forecasts)
        minutes = list(range(1, len(counts) - prediction.HORIZON + 1))
        spans, marks = [], c.mode_trace + [(sc.duration, None)]
        for (t_a, mode), (t_b, _) in zip(marks, marks[1:]):
            if mode == "ga" and t_a < sc.duration:
                spans.append((t_a / 60, min(t_b, sc.duration) / 60))
        ga_share[sc.name] = c.ga_share(sc.duration)
        panels.append((f"{sc.name}  ({sc.mean_demand:.0f} veh/h)", minutes,
                       [prediction.target(counts, m) for m in minutes],
                       [prediction.true_rate(sc, m) for m in minutes],
                       [fc[m] for m in minutes], spans))
    print("\nShare of the demand hour run on the GA plan:", {k: round(v, 2) for k, v in ga_share.items()})

    # ---- outputs ----------------------------------------------------------------------------------
    out = config.RESULTS_DIR
    scores.to_csv(out / "ens_prediction.csv", index=False)
    per_sc.to_csv(out / "ens_prediction_by_scenario.csv")
    pd.DataFrame({"threshold": THRESHOLDS, "train_cost": th_cost}).to_csv(out / "ens_threshold.csv", index=False)
    test_ctrl.to_csv(out / "ens_test.csv", index=False)
    (out / "ens_best.json").write_text(json.dumps({
        "deployed_forecaster": deployed, "threshold_vph": threshold, "horizon_min": prediction.HORIZON,
        "features": prediction.FEATURES, "params": info["params"], "cv_mae": info["cv_mae"],
        "stacking_weights": info["stacking_weights"], "stacking_intercept": info["stacking_intercept"],
        "ga_share_of_hour": ga_share, "fit_seconds": fit_seconds, "simulations": sims,
    }, indent=2, default=float))

    rows = [(LABEL[k], float(scores.loc[scores.predictor == k, "mae"].iloc[0]), KIND[k]) for k in predictors]
    floor = float(scores.loc[scores.kind == "oracle", "mae"].iloc[0])
    plotting.plot_prediction_errors(rows, floor, out / "ens_prediction_mae.png",
                                    "Forecast error on the TEST hours")
    plotting.plot_forecasts(panels, threshold, out / "ens_forecasts.png")
    plotting.plot_threshold(THRESHOLDS, th_cost, ref_cost, (threshold, th_cost[best_i]), out / "ens_threshold.png")
    plotting.plot_method_bars(wait, order, main_methods, "Average wait per vehicle (s)", out / "ens_vs_others.png",
                              "Held-out TEST scenarios: average waiting time")
    print(f"\nFitting the predictors took {fit_seconds:.0f} s; {sims} SUMO simulations in the pool. "
          f"Total time {time.perf_counter() - t_start:.0f} s. Saved to {out}")


if __name__ == "__main__":
    main()

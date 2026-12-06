"""Part 1 - baseline.

Evaluates the fixed-time baseline, and SUMO's actuated control as a reference,
on the held-out TEST scenarios (and on TRAIN for information).

Writes:
    results/baseline_test.csv        one row per (controller, scenario)
    results/baseline_train.csv
    results/baseline_queues.png      queue length over time in each test scenario

Run:  .venv\\Scripts\\python run_baseline.py
"""
import pandas as pd

from traffic import config, plotting, scenarios, simulation
from traffic.controllers import Actuated, FixedTime

COLUMNS = ["avg_wait_s", "avg_travel_time_s", "avg_queue_veh", "max_queue_veh", "throughput_vph", "unfinished"]


def evaluate_all(controllers, scenario_set, record=False):
    rows, series = [], {}
    for ctrl in controllers:
        for sc in scenario_set:
            m = simulation.run(sc, ctrl, record=record)
            if record:
                series[(ctrl.name, sc.name)] = m.pop("timeseries")
            rows.append(m)
            print(f"  {ctrl.name:<14s} {sc.name:<15s} avg wait {m['avg_wait_s']:6.1f} s   "
                  f"queue {m['avg_queue_veh']:5.1f}   ({m['wall_time_s']:.1f} s)")
    return pd.DataFrame(rows), series


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    controllers = [FixedTime(), Actuated()]
    print(f"Baseline: {controllers[0]}")

    print("TEST scenarios")
    test, series = evaluate_all(controllers, scenarios.TEST, record=True)
    test.to_csv(config.RESULTS_DIR / "baseline_test.csv", index=False)

    print("TRAIN scenarios")
    train, _ = evaluate_all(controllers, scenarios.TRAIN)
    train.to_csv(config.RESULTS_DIR / "baseline_train.csv", index=False)

    plotting.plot_queue_timelines(series, scenarios.TEST, config.RESULTS_DIR / "baseline_queues.png")

    pd.set_option("display.width", 160)
    for metric in ("avg_wait_s", "avg_queue_veh", "throughput_vph"):
        print(f"\n{metric} on TEST scenarios")
        table = test.pivot(index="scenario", columns="controller", values=metric)
        print(table.loc[[s.name for s in scenarios.TEST]].round(1))
    print(f"\nSaved tables and figure to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()

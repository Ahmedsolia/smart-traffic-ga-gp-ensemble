"""Run one SUMO simulation of a scenario under a signal controller, and measure it.

SUMO runs in-process through libsumo, which has the same API as TraCI but is
much faster, so GA and GP fitness evaluations are cheap. If libsumo is not
installed, TraCI is used instead (same results, slower). Only one simulation
can run per process at a time; evaluate in parallel with separate processes.

Every method is measured the same way:
    avg_wait_s         average time a vehicle spends stopped (speed < 0.1 m/s),
                       including time waiting to enter the network when a queue
                       reaches back to the start of its approach. This is the
                       main objective for the GA and GP.
    avg_travel_time_s  average time from scheduled departure to leaving the network
    avg_queue_veh      stopped vehicles per approach, averaged over the demand period
    max_queue_veh      longest queue on any approach during the demand period
    throughput_vph     vehicles that finished their trip during the demand period, per hour
    unfinished         vehicles still in the network, or waiting to enter it, at the end
After the demand period the simulation continues with no new arrivals until
the network is empty (for at most CLEARANCE seconds), so that queues a
controller leaves behind still count against it.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config, network  # config sets SUMO_HOME, so it is imported first

import contextlib
import io

_import_output = io.StringIO()
try:
    with contextlib.redirect_stdout(_import_output):  # libsumo prints a harmless pyarrow version notice
        import libsumo as sumo_api
except ImportError:
    import traci as sumo_api
if "pyarrow" not in _import_output.getvalue():  # show anything else it printed
    print(_import_output.getvalue(), end="")

CLEARANCE = 900  # s


def sumo_command(scenario, extra_args=()):
    return [
        config.sumo_binary("sumo"),
        "--net-file", str(config.NET_FILE),
        "--route-files", str(scenario.route_file()),
        "--seed", str(scenario.seed),
        "--step-length", "1",
        "--time-to-teleport", "-1",  # never remove stuck vehicles: their delay must count
        "--no-step-log", "true",
        "--no-warnings", "true",
        "--duration-log.disable", "true",
        *extra_args,
    ]


ABORT_AFTER = 120  # s; early abort is only considered once the network has had time to fill


def run(scenario, controller, record=False, abort_over=None):
    """Simulate `scenario` under `controller` and return a dict of metrics.

    With record=True the dict also holds "timeseries": a DataFrame with the
    queue on each approach and the vehicles waiting to enter, every second.

    With abort_over=N the run stops as soon as more than N vehicles are stopped or
    waiting to enter (after the first ABORT_AFTER seconds) and "aborted" is True. Sensible
    controllers never get near this: even the untuned fixed-time baseline peaks at 71 vehicles
    in the worst of the nine scenarios, and the GP uses a limit of 300. It only
    saves time during evolution, when many random programs gridlock the junction;
    objective.scenario_cost gives an aborted run a fixed high cost. The final
    comparisons of all methods never use it.
    """
    network.ensure_built()
    depart = {vid: t for vid, _, _, t in scenario.vehicles()}
    demand_end = scenario.duration
    queues, pending = [], []
    travel_times, finished_in_demand = [], 0
    aborted = False

    wall_start = time.perf_counter()
    sumo_api.start(sumo_command(scenario, controller.sumo_args()))
    try:
        controller.start(sumo_api)
        t = 0
        while t < demand_end + CLEARANCE:
            if t >= demand_end and sumo_api.simulation.getMinExpectedNumber() == 0:
                break  # network empty, nothing left to measure
            controller.step(sumo_api, t)
            sumo_api.simulationStep()
            t += 1
            queues.append([sumo_api.edge.getLastStepHaltingNumber(e) for e in network.INCOMING_EDGES])
            pending.append(len(sumo_api.simulation.getPendingVehicles()))
            for vid in sumo_api.simulation.getArrivedIDList():
                travel_times.append(t - depart[vid])
                finished_in_demand += t <= demand_end
            if abort_over is not None and t >= ABORT_AFTER and sum(queues[-1]) + pending[-1] > abort_over:
                aborted = True
                break
        unfinished = sumo_api.simulation.getMinExpectedNumber()
    finally:
        sumo_api.close()

    q = np.asarray(queues, dtype=float)  # (seconds, approaches)
    p = np.asarray(pending, dtype=float)
    q_demand = q[:demand_end]
    metrics = {
        "scenario": scenario.name,
        "controller": controller.name,
        "vehicles": len(depart),
        "avg_wait_s": (q.sum() + p.sum()) / len(depart),  # vehicle-seconds stopped per vehicle
        "avg_travel_time_s": float(np.mean(travel_times)) if travel_times else float("nan"),
        "avg_queue_veh": float(q_demand.mean()),
        "max_queue_veh": float(q_demand.max()),
        "throughput_vph": finished_in_demand * 3600 / demand_end,
        "unfinished": int(unfinished),
        "aborted": aborted,
        "sim_seconds": t,
        "wall_time_s": time.perf_counter() - wall_start,
    }
    if record:
        ts = pd.DataFrame(q, columns=[f"queue_{a}" for a in network.APPROACHES])
        ts.insert(0, "t", np.arange(1, len(q) + 1))
        ts["waiting_to_enter"] = p
        metrics["timeseries"] = ts
    return metrics


def evaluate(controller, scenarios):
    """Metrics of `controller` on each scenario, as a DataFrame (one row per scenario)."""
    return pd.DataFrame([run(s, controller) for s in scenarios])

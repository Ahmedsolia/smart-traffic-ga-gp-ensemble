"""The objective shared by the GA and the GP, so both optimise exactly the same thing.

Cost of one scenario (lower is better, in seconds):

    cost = avg_wait_s + QUEUE_WEIGHT * max_queue_veh + UNFINISHED_WEIGHT * unfinished / vehicles

    avg_wait_s   Delay per vehicle: what drivers feel, and the main congestion measure.
                 It also tracks average queue length and travel time closely, so those
                 are not added again.
    max_queue    The longest queue on any approach. It penalises plans that average well
                 but let one approach back up (spill-back), and gives a fairness signal.
                 0.5 s per vehicle: a 20-vehicle peak adds 10 s, the same order as the
                 differences between methods.
    unfinished   Share of vehicles that never got through by the end of the run. A plan that
                 cannot clear the demand would otherwise look better than it is, because
                 the waiting of vehicles still stuck is cut off when the run ends. The weight
                 makes 1 % of vehicles stuck cost 10 s.

The fitness of a controller is its mean cost over the TRAIN scenarios. Throughput is not
included: in these scenarios every plan clears the demand, so throughput is nearly the same
for all methods and carries no signal (see the baseline results).
"""
from __future__ import annotations

import numpy as np

QUEUE_WEIGHT = 0.5
UNFINISHED_WEIGHT = 1000.0
ABORT_COST = 500.0  # fixed cost of a run stopped early because the junction had gridlocked


def scenario_cost(m: dict) -> float:
    """Cost of one simulation result (a metrics dict from simulation.run)."""
    if m.get("aborted"):
        return ABORT_COST
    return (
        m["avg_wait_s"]
        + QUEUE_WEIGHT * m["max_queue_veh"]
        + UNFINISHED_WEIGHT * m["unfinished"] / m["vehicles"]
    )


def fitness(results) -> float:
    """Mean cost over a set of scenario results. This is what GA and GP minimise."""
    return float(np.mean([scenario_cost(m) for m in results]))

"""Run many (controller, scenario) simulations in parallel and count the cost.

GA and GP need thousands of simulations. Each one is independent and deterministic
(the scenario fixes every random draw), so running them on several processes gives
exactly the same results as running them one by one, only faster.

Use it as a context manager:

    with Runner(workers=6) as runner:
        results = runner.run_many([(controller, scenario), ...])   # one metrics dict each, in order
        print(runner.simulations, runner.sim_seconds)

`simulations` counts SUMO runs; `sim_seconds` adds up the wall time of every run, so it is
the cost on a single core, independent of how many workers were used.
On Windows, the script that uses this must be guarded by `if __name__ == "__main__":`.
"""
from __future__ import annotations

import multiprocessing as mp
import os

from . import simulation


def _task(item):
    controller, scenario, kwargs = item
    return simulation.run(scenario, controller, **kwargs)


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 2)  # leave two cores for the rest of the PC


class Runner:
    def __init__(self, workers: int | None = None):
        self.workers = workers or default_workers()
        self.pool = mp.get_context("spawn").Pool(self.workers) if self.workers > 1 else None
        self.simulations = 0
        self.sim_seconds = 0.0

    def run_many(self, pairs, **run_kwargs):
        """Simulate every (controller, scenario) pair; run_kwargs go to simulation.run."""
        items = [(controller, scenario, run_kwargs) for controller, scenario in pairs]
        if self.pool is None:
            results = [_task(item) for item in items]
        else:
            results = self.pool.map(_task, items, chunksize=1)
        self.simulations += len(results)
        self.sim_seconds += sum(r["wall_time_s"] for r in results)
        return results

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

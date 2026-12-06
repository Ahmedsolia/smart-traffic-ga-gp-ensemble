"""Part 4: a signal controller that uses the demand forecast to choose its strategy.

Part 3 showed that the GP rule is the best controller at light and medium traffic but
breaks down near the junction's capacity, where the GA's fixed 49 s plan holds up. This
controller runs the GP rule by default and switches to the GA plan whenever the forecast
says the next 5 minutes will be heavy:

    every minute:  forecast = predictor(arrival counts of the past minutes)
                   mode = GA plan  if forecast >= threshold  else  GP rule

The threshold is chosen on the TRAIN scenarios only (run_ensemble.py). All safety rules
of the GP controller (minimum and maximum green, 3 s yellow, starvation guard) stay in
force, and a change of mode only takes effect at the next point where the current green
may end, so switching never shortens a green below 5 s.

Arrival counts come from SUMO while it runs: a vehicle is counted (on its approach) the
moment it is due to enter the network, whether it can enter or must wait at the edge. No
future information is used, except by the 'oracle' variant, which is given the scenario's
true demand rate as an upper bound on what a perfect forecast could achieve.
"""
from __future__ import annotations

import numpy as np

from . import network
from .gp import GPController
from .network import APPROACHES
from .prediction import MINUTE, features, true_rate

APPROACH_INDEX = {a: i for i, a in enumerate(APPROACHES)}


class ForecastSwitchController(GPController):
    def __init__(self, tree, ga_greens, predictor, threshold, name="hybrid", oracle_scenario=None):
        super().__init__(tree, name=name)
        self.ga_greens = tuple(ga_greens)
        self.predictor = predictor
        self.threshold = float(threshold)
        self.oracle_scenario = oracle_scenario  # only for the oracle variant
        self.forecasts = []   # (minute, forecast in veh/h)
        self.mode_trace = []  # (time, mode) whenever the mode changes

    def start(self, sim):
        super().start(sim)
        self.seen = set()
        self.minute_counts = []
        self.this_minute = np.zeros(len(APPROACHES))
        self.mode = "gp"  # no traffic seen yet: start with the GP rule
        self.forecasts, self.mode_trace = [], [(0, "gp")]

    def _count_arrivals(self, sim):
        for vid in (*sim.simulation.getDepartedIDList(), *sim.simulation.getPendingVehicles()):
            if vid not in self.seen:
                self.seen.add(vid)
                self.this_minute[APPROACH_INDEX[sim.vehicle.getRouteID(vid)[0]]] += 1  # route ids start with the approach

    def _forecast(self, m):
        if self.oracle_scenario is not None:
            return true_rate(self.oracle_scenario, m) if m * MINUTE < self.oracle_scenario.duration else 0.0
        return float(self.predictor.predict(features(np.asarray(self.minute_counts))[None, :])[0])

    def step(self, sim, t):
        self._count_arrivals(sim)
        if t > 0 and t % MINUTE == 0:
            self.minute_counts.append(self.this_minute)
            self.this_minute = np.zeros(len(APPROACHES))
            m = len(self.minute_counts)
            f = self._forecast(m)
            self.forecasts.append((m, f))
            mode = "ga" if f >= self.threshold else "gp"
            if mode != self.mode:
                self.mode = mode
                self.mode_trace.append((t, mode))
        super().step(sim, t)

    def _choose(self, sim, t, green_time):
        if self.mode == "gp":
            return super()._choose(sim, t, green_time)
        # GA plan: the four phases in their fixed order with the GA's green durations
        if green_time < self.ga_greens[self.current]:
            return self.current
        return (self.current + 1) % len(network.PHASES)

    def ga_share(self, t_end):
        """Share of the time in [0, t_end) spent in GA mode."""
        total, marks = 0, self.mode_trace + [(t_end, None)]
        for (start, mode), (end, _) in zip(marks, marks[1:]):
            if mode == "ga":
                total += max(0, min(end, t_end) - start)
        return total / t_end

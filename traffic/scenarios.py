"""Traffic demand scenarios: which vehicles arrive, when, and where they go.

A scenario is a demand profile (vehicles per hour arriving on each approach,
possibly changing over time), the turning proportions and a random seed.
Arrivals are random: in every second a vehicle appears on a movement with
probability rate / 3600 (a Bernoulli process, i.e. approximately Poisson
arrivals). The seed fixes the draw, so every controller is evaluated on
exactly the same vehicles with the same departure times.

TRAIN scenarios are the only ones the GA and GP may use to compute fitness.
TEST scenarios are held out for the final comparison of all methods. They use
different seeds, and some use demand patterns that never appear in training
(a heavier load, east-west dominance, and a peak that moves mid-hour).

Run `python -m traffic.scenarios` to list them.
"""
from __future__ import annotations

import functools
import hashlib
import os
from dataclasses import dataclass

import numpy as np

from . import config
from .network import APPROACHES, MOVEMENTS, TURNS, in_edge, out_edge

HOUR = 3600
# Passenger car with SUMO's default Krauss car-following parameters.
# sigma = driver imperfection; speedDev = spread of desired speeds.
VTYPE = (
    '<vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" '
    'maxSpeed="16.67" speedDev="0.1"/>'
)


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    profile: tuple  # consecutive slices: ((seconds, (N, E, S, W) vehicles/hour), ...)
    turning: tuple = (0.2, 0.6, 0.2)  # share of right, straight and left movements

    @property
    def duration(self) -> int:
        return int(sum(seconds for seconds, _ in self.profile))

    @property
    def mean_demand(self) -> float:
        """Average arrival rate summed over the four approaches (vehicles/hour)."""
        return sum(seconds * sum(rates) for seconds, rates in self.profile) / self.duration

    def vehicles(self):
        """(vehicle id, approach, movement, depart time in s) for every vehicle, by depart time."""
        return _generate(self)

    def route_file(self):
        """SUMO route file for this scenario (written once, then reused)."""
        key = hashlib.sha1(repr((self.seed, self.profile, self.turning, VTYPE)).encode()).hexdigest()[:8]
        path = config.ROUTES_DIR / f"{self.name}_{key}.rou.xml"
        if not path.exists():
            _write_routes(self, path)
        return path


@functools.lru_cache(maxsize=None)
def _generate(sc: Scenario):
    rng = np.random.default_rng(sc.seed)
    trips = []
    start = 0
    for seconds, rates in sc.profile:
        for arm, rate in zip(APPROACHES, rates):
            for move, share in zip(MOVEMENTS, sc.turning):
                p = rate * share / HOUR  # probability of an arrival in each second
                times = start + np.flatnonzero(rng.random(seconds) < p)
                trips.extend((int(t), arm, move) for t in times)
        start += seconds
    trips.sort(key=lambda trip: (trip[0], APPROACHES.index(trip[1]), MOVEMENTS.index(trip[2])))
    return tuple((f"v{i}", arm, move, t) for i, (t, arm, move) in enumerate(trips))


def _write_routes(sc: Scenario, path):
    lines = ["<routes>", "    " + VTYPE]
    for arm in APPROACHES:
        for move in MOVEMENTS:
            edges = f"{in_edge(arm)} {out_edge(TURNS[arm][move])}"
            lines.append(f'    <route id="{arm}_{move}" edges="{edges}"/>')
    for vid, arm, move, t in sc.vehicles():
        lines.append(
            f'    <vehicle id="{vid}" type="car" route="{arm}_{move}" depart="{t}" '
            'departLane="best" departSpeed="max"/>'
        )
    lines.append("</routes>")
    config.ROUTES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.replace(tmp, path)  # atomic, so parallel workers never read a half-written file
    except PermissionError:  # another process wrote it first and SUMO has it open
        tmp.unlink(missing_ok=True)


# ---- demand profiles (vehicles/hour per approach) ------------------------------------

def constant(vph, seconds=HOUR):
    """The same arrival rate on all four approaches."""
    return ((seconds, (vph, vph, vph, vph)),)


def directional(ns, ew, seconds=HOUR):
    """Different arrival rates on the north-south and east-west roads."""
    return ((seconds, (ns, ew, ns, ew)),)


def shifting(heavy, light, seconds=HOUR):
    """North-south is the busy road for the first half, east-west for the second half."""
    half = seconds // 2
    return ((half, (heavy, light, heavy, light)), (seconds - half, (light, heavy, light, heavy)))


def rush_hour(base, peak, seconds=HOUR):
    """Demand ramps up to a peak and back down, in six equal time slices."""
    mid = (base + peak) // 2
    return tuple((seconds // 6, (v, v, v, v)) for v in (base, mid, peak, peak, mid, base))


# ---- the fixed scenario sets ------------------------------------------------------------

TRAIN = (
    Scenario("train_balanced", seed=1, profile=constant(550)),
    Scenario("train_ns_heavy", seed=2, profile=directional(ns=700, ew=350)),
    Scenario("train_rush", seed=3, profile=rush_hour(base=300, peak=750)),
)

TEST = (
    Scenario("low", seed=101, profile=constant(300)),
    Scenario("medium", seed=102, profile=constant(550)),
    Scenario("high", seed=103, profile=constant(800)),
    Scenario("ew_heavy", seed=104, profile=directional(ns=350, ew=700)),
    Scenario("shifting", seed=105, profile=shifting(heavy=700, light=300)),
    Scenario("rush", seed=106, profile=rush_hour(base=300, peak=800)),
)

BY_NAME = {s.name: s for s in TRAIN + TEST}


if __name__ == "__main__":
    for title, group in (("TRAIN (used for GA/GP fitness)", TRAIN), ("TEST (held out)", TEST)):
        print(title)
        for s in group:
            print(
                f"  {s.name:<15s} seed {s.seed:<4d} {s.duration / 60:4.0f} min  "
                f"{s.mean_demand:6.0f} veh/h total  {len(s.vehicles()):5d} vehicles"
            )

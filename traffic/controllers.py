"""Traffic-signal controllers for junction C.

Every controller drives the signal through the TraCI API (`sim` is the libsumo
or traci module):
    sumo_args()   extra SUMO command-line options, e.g. additional files
    start(sim)    called once, right after SUMO starts
    step(sim, t)  called every simulated second, before SUMO advances
"""
from __future__ import annotations

from . import network


class Controller:
    name = "controller"

    def sumo_args(self):
        return []

    def start(self, sim):
        pass

    def step(self, sim, t):
        pass


class FixedTime(Controller):
    """Pre-timed control (the baseline).

    The four green phases always run in the same order and for the same
    durations, each followed by a 3 s yellow. The GA optimises these four
    green durations; the baseline uses a typical untuned plan (30/10/30/10 s).
    """

    def __init__(self, greens=network.BASELINE_GREENS, name="fixed-time"):
        if len(greens) != len(network.PHASES):
            raise ValueError(f"need {len(network.PHASES)} green durations, got {greens}")
        self.greens = tuple(int(round(g)) for g in greens)
        self.name = name

    @property
    def cycle(self) -> int:
        return sum(self.greens) + len(self.greens) * network.YELLOW

    def start(self, sim):
        tl = sim.trafficlight
        phases = []
        for g_state, y_state, green in zip(network.GREEN_STATES, network.YELLOW_STATES, self.greens):
            phases.append(tl.Phase(green, g_state))
            phases.append(tl.Phase(network.YELLOW, y_state))
        tl.setProgramLogic(network.TLS_ID, tl.Logic("fixed", 0, 0, phases))
        tl.setProgram(network.TLS_ID, "fixed")

    def __repr__(self):
        return f"FixedTime(greens={self.greens}, cycle={self.cycle}s)"


class Actuated(Controller):
    """Reference only: SUMO's built-in gap-based actuated control.

    Each green phase lasts at least 5 s and is extended while detectors keep
    seeing vehicles arrive with short time gaps, up to 45 s (through phases)
    or 20 s (left phases). It is the classic adaptive method used in practice,
    so it is a useful bar for the GP-evolved controller to beat.
    """

    name = "sumo-actuated"

    def sumo_args(self):
        return ["--additional-files", str(network.ACTUATED_FILE)]

    def start(self, sim):
        sim.trafficlight.setProgram(network.TLS_ID, "actuated")

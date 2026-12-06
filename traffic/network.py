"""Road network: one signalised four-arm intersection, built with SUMO's netconvert.

Everything is generated from the constants in this file (nodes, edges, lane
connections and the traffic-light program), so the network, the signal phases
and the controllers can never disagree. Run `python -m traffic.network` to
rebuild `sumo/intersection.net.xml`.

Layout (right-hand traffic, 50 km/h, 500 m arms):

                N
                |
         W ---- C ---- E        C = signalised junction (traffic light id "C")
                |
                S

Each approach edge (N2C, E2C, S2C, W2C) has three lanes:
    lane 0  right turn + straight on
    lane 1  straight on
    lane 2  left turn only (dedicated left-turn lane)
Each exit edge (C2N, C2E, C2S, C2W) has two lanes.

Signal plan: four green phases, each followed by a 3 s yellow.
    0  NS_THROUGH  north + south approaches: straight and right
    1  NS_LEFT     north + south approaches: protected left
    2  EW_THROUGH  east + west approaches:   straight and right
    3  EW_LEFT     east + west approaches:   protected left
Lefts only move in their own protected phase, so no green phase has crossing
movements.
"""
from __future__ import annotations

import subprocess

from . import config

TLS_ID = "C"
APPROACHES = ("N", "E", "S", "W")  # fixed order used for arrays and table columns
ARM_LENGTH = 500.0  # m
SPEED = 13.89  # m/s (50 km/h)
YELLOW = 3  # s
BASELINE_GREENS = (30, 10, 30, 10)  # s; a typical pre-timed plan, 92 s cycle

POSITIONS = {
    "C": (0.0, 0.0),
    "N": (0.0, ARM_LENGTH),
    "E": (ARM_LENGTH, 0.0),
    "S": (0.0, -ARM_LENGTH),
    "W": (-ARM_LENGTH, 0.0),
}

# Exit arm of each movement: approach -> {movement: arm the vehicle leaves towards}
TURNS = {
    "N": {"right": "W", "straight": "S", "left": "E"},
    "E": {"right": "N", "straight": "W", "left": "S"},
    "S": {"right": "E", "straight": "N", "left": "W"},
    "W": {"right": "S", "straight": "E", "left": "N"},
}
MOVEMENTS = ("right", "straight", "left")

# Lane connections of every approach: (from lane, movement, lane of the exit edge)
LANE_LINKS = ((0, "right", 0), (0, "straight", 0), (1, "straight", 1), (2, "left", 1))


def in_edge(arm: str) -> str:
    return f"{arm}2C"


def out_edge(arm: str) -> str:
    return f"C2{arm}"


INCOMING_EDGES = tuple(in_edge(a) for a in APPROACHES)
INCOMING_LANES = tuple(f"{in_edge(a)}_{lane}" for a in APPROACHES for lane in range(3))

# Signal links. Link i is character i of every phase state string.
#   (approach, from lane, movement, to lane)
LINKS = tuple((a, fl, m, tl) for a in APPROACHES for fl, m, tl in LANE_LINKS)

PHASES = ("NS_THROUGH", "NS_LEFT", "EW_THROUGH", "EW_LEFT")
_PHASE_MOVES = {
    "NS_THROUGH": ({"N", "S"}, {"right", "straight"}),
    "NS_LEFT": ({"N", "S"}, {"left"}),
    "EW_THROUGH": ({"E", "W"}, {"right", "straight"}),
    "EW_LEFT": ({"E", "W"}, {"left"}),
}


def _served(phase: str, approach: str, movement: str) -> bool:
    arms, moves = _PHASE_MOVES[phase]
    return approach in arms and movement in moves


def _state(phase: str, colour: str) -> str:
    return "".join(colour if _served(phase, a, m) else "r" for a, _, m, _ in LINKS)


GREEN_STATES = tuple(_state(p, "G") for p in PHASES)
YELLOW_STATES = tuple(_state(p, "y") for p in PHASES)

# Incoming lanes released by each green phase (what adaptive controllers observe)
PHASE_LANES = {
    p: tuple(sorted({f"{in_edge(a)}_{fl}" for a, fl, m, _ in LINKS if _served(p, a, m)}))
    for p in PHASES
}

NOD_FILE = config.SUMO_DIR / "intersection.nod.xml"
EDG_FILE = config.SUMO_DIR / "intersection.edg.xml"
CON_FILE = config.SUMO_DIR / "intersection.con.xml"
TLL_FILE = config.SUMO_DIR / "intersection.tll.xml"
ACTUATED_FILE = config.SUMO_DIR / "actuated.add.xml"


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _connection(i, a, fl, m, tl, with_tls=False):
    attrs = f'from="{in_edge(a)}" to="{out_edge(TURNS[a][m])}" fromLane="{fl}" toLane="{tl}"'
    if with_tls:
        attrs += f' tl="{TLS_ID}" linkIndex="{i}"'
    return f"    <connection {attrs}/>"


def write_plain_xml(greens=BASELINE_GREENS):
    """Write the SUMO plain-XML description of the intersection (input to netconvert)."""
    config.SUMO_DIR.mkdir(parents=True, exist_ok=True)

    nodes = ["<nodes>"]
    for n, (x, y) in POSITIONS.items():
        extra = f' type="traffic_light" tl="{TLS_ID}"' if n == "C" else ""
        nodes.append(f'    <node id="{n}" x="{x:.1f}" y="{y:.1f}"{extra}/>')
    _write(NOD_FILE, nodes + ["</nodes>"])

    edges = ["<edges>"]
    for a in APPROACHES:
        edges.append(f'    <edge id="{in_edge(a)}" from="{a}" to="C" numLanes="3" speed="{SPEED}"/>')
        edges.append(f'    <edge id="{out_edge(a)}" from="C" to="{a}" numLanes="2" speed="{SPEED}"/>')
    _write(EDG_FILE, edges + ["</edges>"])

    cons = ["<connections>"] + [_connection(i, *link) for i, link in enumerate(LINKS)]
    _write(CON_FILE, cons + ["</connections>"])

    tll = ["<tlLogics>", f'    <tlLogic id="{TLS_ID}" type="static" programID="baseline" offset="0">']
    for g_state, y_state, green in zip(GREEN_STATES, YELLOW_STATES, greens):
        tll.append(f'        <phase duration="{green}" state="{g_state}"/>')
        tll.append(f'        <phase duration="{YELLOW}" state="{y_state}"/>')
    tll.append("    </tlLogic>")
    tll += [_connection(i, *link, with_tls=True) for i, link in enumerate(LINKS)]
    _write(TLL_FILE, tll + ["</tlLogics>"])


def write_actuated_program(min_green=5, max_greens=(45, 20, 45, 20)):
    """SUMO's built-in gap-based actuated program, used as a reference controller.

    A green phase is extended while detectors keep seeing vehicles arrive with
    short time gaps, between its minDur and maxDur. SUMO places the detectors
    automatically.
    """
    lines = ["<additional>", f'    <tlLogic id="{TLS_ID}" type="actuated" programID="actuated" offset="0">']
    for g_state, y_state, max_g in zip(GREEN_STATES, YELLOW_STATES, max_greens):
        lines.append(
            f'        <phase duration="{min_green}" minDur="{min_green}" maxDur="{max_g}" state="{g_state}"/>'
        )
        lines.append(f'        <phase duration="{YELLOW}" state="{y_state}"/>')
    _write(ACTUATED_FILE, lines + ["    </tlLogic>", "</additional>"])


def build(verbose=True):
    """Generate the plain-XML files and compile them into sumo/intersection.net.xml."""
    write_plain_xml()
    write_actuated_program()
    cmd = [
        config.sumo_binary("netconvert"),
        "--node-files", str(NOD_FILE),
        "--edge-files", str(EDG_FILE),
        "--connection-files", str(CON_FILE),
        "--tllogic-files", str(TLL_FILE),
        "--no-turnarounds", "true",
        "--output-file", str(config.NET_FILE),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"netconvert failed:\n{result.stdout}\n{result.stderr}")
    if verbose:
        messages = (result.stdout + result.stderr).strip()
        print(f"Built {config.NET_FILE}" + (f"\nnetconvert says:\n{messages}" if messages else ""))


def ensure_built():
    if not config.NET_FILE.exists() or not ACTUATED_FILE.exists():
        build(verbose=False)


if __name__ == "__main__":
    build()
    print(f"{len(LINKS)} signal links, phases:")
    for p, g in zip(PHASES, GREEN_STATES):
        print(f"  {p:<11s} {g}   lanes: {', '.join(PHASE_LANES[p])}")

"""Part 3 - Genetic Programming: evolve an adaptive signal-control rule.

What is evolved
    A program (an expression tree) that gives every signal phase a priority score from the
    live traffic readings. Every second, once the current green has run its minimum time,
    the controller scores the four phases and gives green to the highest score. The
    program decides *which phase next and when to switch*; it is not a fixed vector of
    numbers as in the GA, and it can react to the traffic it sees.

Information available to the program (terminals), computed for the phase being scored
    Q  queue: stopped vehicles on the lanes this phase would serve
    W  waiting: total seconds those stopped vehicles have waited so far
    N  vehicles on those lanes, moving or stopped (demand that is arriving)
    A  age: seconds since this phase last had green (0 if it is green now)
    G  green time so far, if this phase is green now (else 0)
    C  1 if this phase is green now, else 0
    X  queue on the lanes of all the other phases (competing demand)
    plus random constants in [-5, 5]

Function set (7)
    +   -   *   /  (protected: a / b = 1 when |b| < 1e-6)   max   min
    if>0(a, b, c)  =  b if a > 0 else c

Safety rules, enforced by the controller, so no evolved program can break them
    * a phase stays green for at least MIN_GREEN = 5 s and at most MAX_GREEN = 60 s
      (the same limits the GA was given);
    * every change of phase goes through a 3 s yellow;
    * the phases are mutually exclusive by construction (left turns are protected);
    * a phase with vehicles waiting that has been red for MAX_RED = 120 s is served next,
      so no approach can be starved by a bad rule.

Fitness (to minimise)
    traffic cost on the TRAIN scenarios (objective.py, the same as the GA's)
    + PARSIMONY * number of nodes, which discourages needlessly large programs.
    Program size is also limited: at most MAX_DEPTH = 6 levels and MAX_SIZE = 40 nodes.
    A program that gridlocks the junction (more than ABORT_OVER = 300 vehicles stopped) is
    stopped early and given a fixed high cost, which only saves time during evolution.

Evolution (as in Lab 7)
    Initial population   ramped half-and-half, depth 2-4
    Selection            tournament of 3
    Crossover (80 %)     subtree crossover: a random subtree of one parent is replaced by a
                         random subtree of the other (a function node is picked 90 % of the
                         time); a child that breaks the size limits is retried, then dropped
    Mutation             subtree mutation (15 %): a random subtree is replaced by a new random
                         one of depth <= 3; constant mutation (15 %): one constant gets
                         Gaussian noise, sigma = 1
    Elitism              the 2 best programs survive unchanged
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from traci import constants as tc  # numeric ids of the lane variables we read

from . import network, objective
from .controllers import Controller

MIN_GREEN, MAX_GREEN, MAX_RED = 5, 60, 120
MAX_DEPTH, MAX_SIZE = 6, 40
PARSIMONY = 0.03  # seconds of cost per node
ABORT_OVER = 300  # stopped or waiting vehicles that mean the junction has gridlocked

TERMINALS = ("Q", "W", "N", "A", "G", "C", "X")
ARITY = {"+": 2, "-": 2, "*": 2, "/": 2, "max": 2, "min": 2, "if>0": 3}
FUNCTIONS = tuple(ARITY)


# ---- the tree -----------------------------------------------------------------------------

class Node:
    """A function node (op is a name in FUNCTIONS, kids are its arguments), a terminal
    (op is a name in TERMINALS) or a constant (op is a float)."""

    __slots__ = ("op", "kids")

    def __init__(self, op, kids=()):
        self.op = op
        self.kids = list(kids)

    def copy(self):
        return Node(self.op, [k.copy() for k in self.kids])

    def size(self) -> int:
        return 1 + sum(k.size() for k in self.kids)

    def depth(self) -> int:
        return 1 + max((k.depth() for k in self.kids), default=0)

    def is_const(self) -> bool:
        return isinstance(self.op, float)

    def __str__(self):  # readable infix form; also the cache key
        if self.is_const():
            return f"{self.op:g}"
        if not self.kids:
            return self.op
        a = [str(k) for k in self.kids]
        if self.op in ("+", "-", "*", "/"):
            return f"({a[0]} {self.op} {a[1]})"
        if self.op in ("max", "min"):
            return f"{self.op}({a[0]}, {a[1]})"
        return f"(IF {a[0]} > 0 THEN {a[1]} ELSE {a[2]})"

    def to_python(self) -> str:
        if self.is_const():
            return f"({self.op!r})"
        if not self.kids:
            return self.op
        a = [k.to_python() for k in self.kids]
        if self.op in ("+", "-", "*"):
            return f"({a[0]} {self.op} {a[1]})"
        if self.op == "/":
            return f"pdiv({a[0]}, {a[1]})"
        if self.op in ("max", "min"):
            return f"{self.op}({a[0]}, {a[1]})"
        return f"({a[1]} if {a[0]} > 0 else {a[2]})"

    def to_obj(self):
        """Plain lists, for saving as JSON."""
        return [self.op, [k.to_obj() for k in self.kids]]

    @staticmethod
    def from_obj(obj):
        op, kids = obj
        return Node(float(op) if isinstance(op, (int, float)) else op, [Node.from_obj(k) for k in kids])


def pdiv(a, b):
    return a / b if abs(b) > 1e-6 else 1.0


def compile_tree(tree: Node):
    """A fast Python function score(Q, W, N, A, G, C, X) for the tree.

    The source is generated from the tree's own nodes, which only contain the names above
    and numbers, and is run with no builtins except max and min.
    """
    code = "lambda Q, W, N, A, G, C, X: " + tree.to_python()
    return eval(compile(code, "<gp>", "eval"), {"__builtins__": {}, "max": max, "min": min, "pdiv": pdiv})


def simplify(tree: Node) -> Node:
    """Constant folding and removal of dead branches, for readable display only."""
    kids = [simplify(k) for k in tree.kids]
    op = tree.op
    if not kids:
        return Node(op)
    if op == "if>0":
        if kids[0].is_const():
            return kids[1] if kids[0].op > 0 else kids[2]
        if str(kids[1]) == str(kids[2]):
            return kids[1]
    elif all(k.is_const() for k in kids):
        a, b = kids[0].op, kids[1].op
        value = {"+": a + b, "-": a - b, "*": a * b, "/": pdiv(a, b), "max": max(a, b), "min": min(a, b)}[op]
        return Node(round(float(value), 2))
    elif op in ("max", "min") and str(kids[0]) == str(kids[1]):
        return kids[0]
    elif op == "-" and str(kids[0]) == str(kids[1]):
        return Node(0.0)
    return Node(op, kids)


def fully_simplify(tree: Node) -> Node:
    prev = None
    while str(tree) != prev:
        prev, tree = str(tree), simplify(tree)
    return tree


# ---- random trees and genetic operators ------------------------------------------------------

def random_terminal(rng) -> Node:
    if rng.random() < 0.3:
        return Node(round(float(rng.uniform(-5, 5)), 2))
    return Node(TERMINALS[rng.integers(len(TERMINALS))])


def gen_tree(rng, max_depth, full, p_leaf=0.3) -> Node:
    """'full' makes every branch reach max_depth; 'grow' may stop early."""
    if max_depth <= 1 or (not full and rng.random() < p_leaf):
        return random_terminal(rng)
    op = FUNCTIONS[rng.integers(len(FUNCTIONS))]
    return Node(op, [gen_tree(rng, max_depth - 1, full, p_leaf) for _ in range(ARITY[op])])


def ramped_half_and_half(rng, n, min_depth=2, max_depth=4, unique=False):
    """n random trees, depths ramped from min_depth to max_depth, half 'full' and half 'grow'.
    With unique=True no two trees are the same expression."""
    depths = list(range(min_depth, max_depth + 1))
    trees, seen = [], set()
    for i in range(n):
        for _ in range(100):
            tree = gen_tree(rng, depths[i % len(depths)], full=(i // len(depths)) % 2 == 0)
            if not unique or str(tree) not in seen:
                break
        seen.add(str(tree))
        trees.append(tree)
    return trees


def _entries(tree, parent=None, idx=-1, out=None):
    out = [] if out is None else out
    out.append((tree, parent, idx))
    for i, k in enumerate(tree.kids):
        _entries(k, tree, i, out)
    return out


def _pick(tree, rng):
    """Random (node, parent, index): a function node 90 % of the time, as in Koza's GP."""
    entries = _entries(tree)
    functions = [e for e in entries if e[0].kids]
    pool = functions if functions and rng.random() < 0.9 else entries
    return pool[rng.integers(len(pool))]


def within_limits(tree: Node) -> bool:
    return tree.depth() <= MAX_DEPTH and tree.size() <= MAX_SIZE


def _graft(tree, rng, make_donor, tries=8):
    for _ in range(tries):
        child = tree.copy()
        _, parent, idx = _pick(child, rng)
        donor = make_donor()
        if parent is None:
            child = donor
        else:
            parent.kids[idx] = donor
        if within_limits(child):
            return child
    return tree.copy()


def crossover(p1: Node, p2: Node, rng) -> Node:
    """Subtree crossover: a random subtree of p1 is replaced by a copy of one from p2."""
    return _graft(p1, rng, lambda: _pick(p2, rng)[0].copy())


def subtree_mutation(tree: Node, rng) -> Node:
    return _graft(tree, rng, lambda: gen_tree(rng, 3, full=False))


def constant_mutation(tree: Node, rng) -> Node:
    tree = tree.copy()
    consts = [n for n, _, _ in _entries(tree) if n.is_const()]
    if consts:
        node = consts[rng.integers(len(consts))]
        node.op = round(node.op + float(rng.normal(0.0, 1.0)), 2)
    return tree


def tournament_select(pop, rng, k) -> Node:
    """The population is sorted best first, so the lowest sampled index wins."""
    return pop[int(rng.integers(0, len(pop), k).min())]


# ---- the traffic controller -----------------------------------------------------------------

class GPController(Controller):
    """Gives green to the phase the evolved program scores highest (see the module docstring)."""

    def __init__(self, tree: Node, name="gp-adaptive"):
        self.tree = tree
        self.name = name
        self.trace = []  # (time, phase) every time a phase turns green

    def start(self, sim):
        tl = sim.trafficlight
        phases = []
        for green, yellow in zip(network.GREEN_STATES, network.YELLOW_STATES):
            phases.append(tl.Phase(100000, green))  # phases never time out: this controller switches them
            phases.append(tl.Phase(100000, yellow))
        tl.setProgramLogic(network.TLS_ID, tl.Logic("gp", 0, 0, phases))
        tl.setProgram(network.TLS_ID, "gp")
        tl.setPhase(network.TLS_ID, 0)
        for lane in network.INCOMING_LANES:
            sim.lane.subscribe(lane, [tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_VEHICLE_HALTING_NUMBER, tc.VAR_WAITING_TIME])
        self.score = compile_tree(self.tree)
        self.phase_lanes = [network.PHASE_LANES[p] for p in network.PHASES]
        self.current, self.next = 0, 0
        self.green_start, self.yellow_left = 0, 0
        self.red_since = [0] * len(network.PHASES)  # when each phase last lost green
        self.trace = [(0, 0)]

    def step(self, sim, t):
        tl = sim.trafficlight
        if self.yellow_left:  # in a yellow: count it down, then turn the next phase green
            self.yellow_left -= 1
            if not self.yellow_left:
                self.current, self.green_start = self.next, t
                tl.setPhase(network.TLS_ID, 2 * self.current)
                self.trace.append((t, self.current))
            return
        green_time = t - self.green_start
        if green_time < MIN_GREEN:
            return
        choice = self._choose(sim, t, green_time)
        if choice != self.current:
            tl.setPhase(network.TLS_ID, 2 * self.current + 1)  # yellow of the current phase
            self.red_since[self.current] = t
            self.next, self.yellow_left = choice, network.YELLOW

    def _choose(self, sim, t, green_time) -> int:
        readings = sim.lane.getAllSubscriptionResults()
        feats = []  # (queue, waiting time, vehicles) of the lanes each phase serves
        for lanes in self.phase_lanes:
            q = w = n = 0.0
            for lane in lanes:
                r = readings.get(lane)
                if r:
                    q += r[tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                    w += r[tc.VAR_WAITING_TIME]
                    n += r[tc.LAST_STEP_VEHICLE_NUMBER]
            feats.append((q, w, n))
        cur = self.current
        others = [p for p in range(len(feats)) if p != cur]

        starved = [(t - self.red_since[p], p) for p in others if feats[p][2] > 0 and t - self.red_since[p] >= MAX_RED]
        if starved:
            return max(starved)[1]

        total_q = sum(f[0] for f in feats)
        ages = [0.0 if p == cur else float(t - self.red_since[p]) for p in range(len(feats))]
        scores = []
        for p, (q, w, n) in enumerate(feats):
            is_cur = p == cur
            s = self.score(q, w, n, ages[p], float(green_time) if is_cur else 0.0, 1.0 if is_cur else 0.0, total_q - q)
            scores.append(s if math.isfinite(s) else -1e18)
        # Ties: keep the current phase, otherwise take the phase that has waited longest.
        if green_time >= MAX_GREEN:
            return max(others, key=lambda p: (scores[p], ages[p]))
        return max(range(len(feats)), key=lambda p: (scores[p], p == cur, ages[p]))


# ---- fitness evaluation with a cache ----------------------------------------------------------

@dataclass(frozen=True)
class GPConfig:
    pop_size: int = 50
    generations: int = 20
    elite: int = 2
    tournament: int = 3
    cx_rate: float = 0.8
    mut_subtree: float = 0.15
    mut_const: float = 0.15
    dedupe: bool = True  # never allow two identical programs in one population
    seed: int = 0


class Evaluator:
    """Fitness of programs: mean traffic cost over `scenarios` plus the size penalty.

    calls    fitness values requested (repeats come from the cache)
    unique   distinct programs actually simulated; each costs len(scenarios) simulations
    """

    def __init__(self, runner, scenarios):
        self.runner = runner
        self.scenarios = tuple(scenarios)
        self.cache: dict[str, tuple[float, float]] = {}  # expression -> (traffic cost, fitness)
        self.calls = 0
        self.aborted = 0  # simulations stopped early because the junction gridlocked

    @property
    def unique(self) -> int:
        return len(self.cache)

    def traffic_cost(self, tree) -> float:
        return self.cache[str(tree)][0]

    def __call__(self, population) -> np.ndarray:
        keys = [str(t) for t in population]
        self.calls += len(keys)
        new, seen = [], set()
        for key, tree in zip(keys, population):
            if key not in self.cache and key not in seen:
                seen.add(key)
                new.append((key, tree))
        if new:
            pairs = [(GPController(tree), s) for _, tree in new for s in self.scenarios]
            results = self.runner.run_many(pairs, abort_over=ABORT_OVER)
            self.aborted += sum(bool(r["aborted"]) for r in results)
            n = len(self.scenarios)
            for i, (key, tree) in enumerate(new):
                cost = objective.fitness(results[i * n:(i + 1) * n])
                self.cache[key] = (cost, cost + PARSIMONY * tree.size())
        return np.array([self.cache[k][1] for k in keys])


# ---- the algorithms -----------------------------------------------------------------------------

def _record(history, g, pop, fit, best_f, evaluator):
    i = int(np.argmin(fit))
    history.append({
        "generation": g,
        "best": float(fit[i]),
        "best_cost": evaluator.traffic_cost(pop[i]),
        "mean": float(fit.mean()),
        "worst": float(fit.max()),
        "best_so_far": float(best_f),
        "unique_evals": evaluator.unique,
        "best_size": pop[i].size(),
        "mean_size": float(np.mean([t.size() for t in pop])),
        "distinct_in_pop": len({str(t) for t in pop}),
        "best_expr": str(pop[i]),
    })


def _make_child(pop, rng, cfg, seen):
    """Breed one child. With cfg.dedupe it must differ from every program already in the next
    population: breeding is retried, forcing a subtree mutation when the parents are too alike
    (for instance two copies of the same program), and as a last resort a fresh random program
    joins the population."""
    for attempt in range(30 if cfg.dedupe else 1):
        p1 = tournament_select(pop, rng, cfg.tournament)
        p2 = tournament_select(pop, rng, cfg.tournament)
        child = crossover(p1, p2, rng) if rng.random() < cfg.cx_rate else p1.copy()
        if (cfg.dedupe and attempt >= 3) or rng.random() < cfg.mut_subtree:
            child = subtree_mutation(child, rng)
        if rng.random() < cfg.mut_const:
            child = constant_mutation(child, rng)
        if not cfg.dedupe or str(child) not in seen:
            return child
    for _ in range(100):
        child = gen_tree(rng, 4, full=False)
        if str(child) not in seen:
            break
    return child


def run_gp(evaluator: Evaluator, cfg: GPConfig, verbose=False) -> dict:
    """Evolve control programs. Returns the best program, its fitness, the history and the cost."""
    rng = np.random.default_rng(cfg.seed)
    sims0, cpu0, t0 = evaluator.runner.simulations, evaluator.runner.sim_seconds, time.perf_counter()
    pop = ramped_half_and_half(rng, cfg.pop_size, unique=cfg.dedupe)
    history, best_tree, best_f = [], None, np.inf

    for g in range(cfg.generations):
        fit = evaluator(pop)
        order = np.argsort(fit, kind="stable")  # best first
        pop, fit = [pop[i] for i in order], fit[order]
        if fit[0] < best_f:
            best_tree, best_f = pop[0].copy(), float(fit[0])
        _record(history, g, pop, fit, best_f, evaluator)
        if verbose:
            h = history[-1]
            print(f"  gen {g:2d}  best {h['best']:7.2f} (traffic {h['best_cost']:6.2f}, {h['best_size']:2d} nodes)  "
                  f"mean {h['mean']:8.2f}  programs so far {h['unique_evals']}")
        if g == cfg.generations - 1:
            break

        new = [p.copy() for p in pop[:cfg.elite]]  # elitism
        seen = {str(p) for p in new}
        while len(new) < cfg.pop_size:
            child = _make_child(pop, rng, cfg, seen)
            seen.add(str(child))
            new.append(child)
        pop = new

    return _summary(evaluator, best_tree, best_f, history, sims0, cpu0, t0)


def run_random_programs(evaluator: Evaluator, budget: int, batch: int, seed: int) -> dict:
    """Sanity check: random programs (same generator as the initial population) until `budget`
    distinct ones have been simulated."""
    rng = np.random.default_rng(seed)
    sims0, cpu0, t0 = evaluator.runner.simulations, evaluator.runner.sim_seconds, time.perf_counter()
    history, best_tree, best_f, g = [], None, np.inf, 0
    while evaluator.unique < budget:
        pop = ramped_half_and_half(rng, batch)
        fit = evaluator(pop)
        i = int(np.argmin(fit))
        if fit[i] < best_f:
            best_tree, best_f = pop[i].copy(), float(fit[i])
        _record(history, g, pop, fit, best_f, evaluator)
        g += 1
    return _summary(evaluator, best_tree, best_f, history, sims0, cpu0, t0)


def _summary(evaluator, best_tree, best_f, history, sims0, cpu0, t0) -> dict:
    return {
        "best_tree": best_tree.to_obj(),
        "best_expr": str(best_tree),
        "best_fitness": best_f,
        "best_cost": evaluator.traffic_cost(best_tree),
        "best_size": best_tree.size(),
        "history": history,
        "fitness_calls": evaluator.calls,
        "distinct_programs": evaluator.unique,
        "simulations": evaluator.runner.simulations - sims0,
        "aborted_simulations": evaluator.aborted,
        "sim_cpu_seconds": evaluator.runner.sim_seconds - cpu0,
        "wall_seconds": time.perf_counter() - t0,
    }

"""Part 2 - Genetic Algorithm that tunes the pre-timed signal plan.

Chromosome
    Four integers, the green duration in seconds of each phase, in the fixed signal order
    (NS_THROUGH, NS_LEFT, EW_THROUGH, EW_LEFT):   [g0, g1, g2, g3]
    Every gene lies in [MIN_GREEN, MAX_GREEN] = [5, 60] s. The 5 s lower bound keeps every
    movement served in each cycle and long enough for the queue to start discharging; the
    60 s upper bound stops one phase from monopolising the junction. The 3 s yellow after
    each phase is fixed, so the cycle length is sum(greens) + 12 s and is optimised
    implicitly: the GA can shorten or lengthen the cycle by changing the greens.
    The search space has 56^4 = 9.8 million plans, far too many to simulate exhaustively
    (each plan costs three simulations), so a search method is needed.

Fitness (to minimise)
    Mean cost over the TRAIN scenarios; see objective.py. Test scenarios are never used.

Selection   Tournament of 3 (as in Labs 6 and 7). It needs no fitness scaling, works for
            minimisation as it is, and its pressure is tuned by one number.
Crossover   Blend crossover (BLX-alpha): each child gene is drawn uniformly from the range
            spanned by the two parents' genes, widened by alpha = 0.3 on both sides, then
            rounded. Genes are quantities with a smooth effect on delay, so a child between
            the parents is usually a sensible plan, and the widening lets the search move
            slightly beyond them. With only 4 genes, one-point crossover would just copy
            whole halves of a parent and explore very little.
Mutation    Each gene changes with probability 0.25 by Gaussian noise (sigma = 6 s), then is
            rounded and clipped into the allowed range. Small steps refine a plan, while the
            occasional large step escapes poor regions.
Elitism     The 2 best plans pass unchanged to the next generation, so the best fitness never
            gets worse. Their fitness is not simulated again.
Evaluation  Plans seen before are looked up in a cache, so the cost counts distinct plans.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import network, objective
from .controllers import FixedTime

MIN_GREEN, MAX_GREEN = 5, 60
N_GENES = len(network.PHASES)


@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 24
    generations: int = 20
    elite: int = 2
    tournament: int = 3
    cx_rate: float = 0.8
    blx_alpha: float = 0.3
    mut_prob: float = 0.25
    mut_sigma: float = 6.0
    seed: int = 0


# ---- representation and operators -------------------------------------------------------

def repair(x) -> np.ndarray:
    """Round to whole seconds and clip into the allowed range."""
    return np.clip(np.rint(x), MIN_GREEN, MAX_GREEN).astype(int)


def random_individual(rng) -> np.ndarray:
    return rng.integers(MIN_GREEN, MAX_GREEN + 1, size=N_GENES)


def blend_crossover(p1, p2, rng, alpha) -> np.ndarray:
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    spread = hi - lo
    return repair(rng.uniform(lo - alpha * spread, hi + alpha * spread))


def mutate(x, rng, prob, sigma) -> np.ndarray:
    x = x.astype(float)
    mask = rng.random(N_GENES) < prob
    x[mask] += rng.normal(0.0, sigma, mask.sum())
    return repair(x)


def tournament_select(pop, rng, k) -> np.ndarray:
    """The population is sorted best first, so the lowest sampled index wins."""
    return pop[rng.integers(0, len(pop), k).min()]


# ---- fitness evaluation with a cache ----------------------------------------------------

class Evaluator:
    """Fitness of fixed-time plans: mean cost over `scenarios`, with a cache.

    calls    fitness values requested (including repeats served from the cache)
    unique   distinct plans actually simulated; each costs len(scenarios) simulations
    """

    def __init__(self, runner, scenarios):
        self.runner = runner
        self.scenarios = tuple(scenarios)
        self.cache: dict[tuple, float] = {}
        self.calls = 0

    @property
    def unique(self) -> int:
        return len(self.cache)

    def __call__(self, population) -> np.ndarray:
        keys = [tuple(int(g) for g in ind) for ind in population]
        self.calls += len(keys)
        new = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if new:
            pairs = [(FixedTime(k), s) for k in new for s in self.scenarios]
            results = self.runner.run_many(pairs)
            n = len(self.scenarios)
            for i, k in enumerate(new):
                self.cache[k] = objective.fitness(results[i * n:(i + 1) * n])
        return np.array([self.cache[k] for k in keys])


# ---- the algorithms ---------------------------------------------------------------------

def _record(history, g, pop, fit, best_f, evaluator):
    history.append({
        "generation": g,
        "best": float(fit.min()),
        "mean": float(fit.mean()),
        "worst": float(fit.max()),
        "best_so_far": float(best_f),
        "unique_evals": evaluator.unique,
        "best_greens": tuple(int(v) for v in pop[int(np.argmin(fit))]),
    })


def run_ga(evaluator: Evaluator, cfg: GAConfig, verbose=False) -> dict:
    """Evolve fixed-time plans. Returns the best plan, its fitness, the history and the cost."""
    rng = np.random.default_rng(cfg.seed)
    sims0, cpu0, t0 = evaluator.runner.simulations, evaluator.runner.sim_seconds, time.perf_counter()
    pop = np.array([random_individual(rng) for _ in range(cfg.pop_size)])
    history, best_x, best_f = [], None, np.inf

    for g in range(cfg.generations):
        fit = evaluator(pop)
        order = np.argsort(fit, kind="stable")  # best first
        pop, fit = pop[order], fit[order]
        if fit[0] < best_f:
            best_x, best_f = pop[0].copy(), float(fit[0])
        _record(history, g, pop, fit, best_f, evaluator)
        if verbose:
            h = history[-1]
            print(f"  gen {g:2d}  best {h['best']:6.2f}  mean {h['mean']:6.2f}  "
                  f"plan {h['best_greens']}  distinct plans so far {h['unique_evals']}")
        if g == cfg.generations - 1:
            break

        new = [p.copy() for p in pop[:cfg.elite]]  # elitism
        while len(new) < cfg.pop_size:
            p1 = tournament_select(pop, rng, cfg.tournament)
            p2 = tournament_select(pop, rng, cfg.tournament)
            child = blend_crossover(p1, p2, rng, cfg.blx_alpha) if rng.random() < cfg.cx_rate else p1.copy()
            new.append(mutate(child, rng, cfg.mut_prob, cfg.mut_sigma))
        pop = np.array(new)

    return _summary(evaluator, best_x, best_f, history, sims0, cpu0, t0)


def run_random_search(evaluator: Evaluator, budget: int, batch: int, seed: int) -> dict:
    """Sanity check: sample plans uniformly at random until `budget` distinct plans are simulated."""
    rng = np.random.default_rng(seed)
    sims0, cpu0, t0 = evaluator.runner.simulations, evaluator.runner.sim_seconds, time.perf_counter()
    history, best_x, best_f, g = [], None, np.inf, 0
    while evaluator.unique < budget:
        n = min(batch, budget - evaluator.unique)
        pop = np.array([random_individual(rng) for _ in range(n)])
        fit = evaluator(pop)
        if fit.min() < best_f:
            best_x, best_f = pop[int(np.argmin(fit))].copy(), float(fit.min())
        _record(history, g, pop, fit, best_f, evaluator)
        g += 1
    return _summary(evaluator, best_x, best_f, history, sims0, cpu0, t0)


def _summary(evaluator, best_x, best_f, history, sims0, cpu0, t0) -> dict:
    return {
        "best_greens": tuple(int(v) for v in best_x),
        "best_fitness": best_f,
        "history": history,
        "fitness_calls": evaluator.calls,
        "distinct_plans": evaluator.unique,
        "simulations": evaluator.runner.simulations - sims0,
        "sim_cpu_seconds": evaluator.runner.sim_seconds - cpu0,
        "wall_seconds": time.perf_counter() - t0,
    }

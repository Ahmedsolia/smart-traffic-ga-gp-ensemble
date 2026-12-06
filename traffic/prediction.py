"""Part 4: predict the traffic demand of the next 5 minutes, with single models and ensembles.

What is predicted
    The number of vehicles that will arrive at the junction (all four approaches) in the
    next HORIZON minutes, expressed as a rate in vehicles/hour. It is the measure the
    controller needs to decide whether traffic is about to become heavy.

What the predictor may see
    Only arrival counts from the past, per approach and per whole minute, as an upstream
    loop detector would report them. The counts are taken from the scenario's vehicle list
    (vehicles are counted when they are due to arrive), which is exactly what the live
    controller in traffic/hybrid.py counts inside SUMO. Arrivals do not depend on the
    signal control, so the prediction data needs no simulation.

Data
    Training: PRED_TRAIN, 120 synthetic hours with randomly changing demand (see
    random_demand_scenario). They share no seed and no demand pattern with the TEST
    scenarios, and are separate from the TRAIN scenarios used by the GA and GP.
    Test: the six TEST scenarios, the same ones every controller is judged on.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .network import APPROACHES
from .scenarios import HOUR, Scenario

MINUTE = 60
HORIZON = 5  # minutes ahead
WINDOWS = (1, 2, 5, 10, 15)  # minutes of history summarised by the features
NS = [APPROACHES.index(a) for a in ("N", "S")]
EW = [APPROACHES.index(a) for a in ("E", "W")]
FOLDS = 5


# ---- synthetic demand for training the predictors --------------------------------------------

def random_demand_scenario(seed: int, slice_s=300, n_slices=12) -> Scenario:
    """One hour whose demand changes every 5 minutes, separately on each road.

    Each road (north-south, east-west) starts at a random level between 150 and 850
    vehicles/hour per approach. In every later 5-minute slice it either jumps to a new
    random level (probability 0.15) or drifts by a random factor of about +-10 %.
    This covers steady, drifting and suddenly changing traffic without copying any
    TEST pattern.
    """
    rng = np.random.default_rng(seed)
    levels = rng.uniform(150, 850, size=2)
    profile = []
    for _ in range(n_slices):
        ns, ew = (int(round(v)) for v in levels)
        profile.append((slice_s, (ns, ew, ns, ew)))
        jump = rng.random(2) < 0.15
        levels = np.where(jump, rng.uniform(150, 850, size=2), levels * np.exp(rng.normal(0, 0.1, size=2)))
        levels = np.clip(levels, 100, 900)
    return Scenario(f"pred_{seed}", seed=seed, profile=tuple(profile))


PRED_TRAIN = tuple(random_demand_scenario(2000 + i) for i in range(120))


# ---- counts, features and targets ---------------------------------------------------------------

def counts_per_minute(sc: Scenario) -> np.ndarray:
    """Arrivals in each whole minute of the demand period, per approach: shape (minutes, 4)."""
    c = np.zeros((sc.duration // MINUTE, len(APPROACHES)))
    for _, arm, _, t in sc.vehicles():
        c[t // MINUTE, APPROACHES.index(arm)] += 1
    return c


FEATURES = ([f"total_rate_{w}min" for w in WINDOWS]
            + ["ns_rate_5min", "ew_rate_5min", "ns_rate_15min", "ew_rate_15min",
               "trend_5min", "history_min"])
PERSISTENCE_FEATURE = FEATURES.index("total_rate_5min")


def _rate(c, w, cols=None):
    last = c[-w:]
    if len(last) == 0:
        return 0.0
    x = last if cols is None else last[:, cols]
    return float(x.sum()) * MINUTE / len(last)  # vehicles/hour


def features(history: np.ndarray) -> np.ndarray:
    """Feature vector from the per-minute counts seen so far (shape (minutes, 4)).

    Rates use as much history as exists when fewer minutes than the window are available.
    """
    h = len(history)
    f = [_rate(history, w) for w in WINDOWS]
    f += [_rate(history, 5, NS), _rate(history, 5, EW), _rate(history, 15, NS), _rate(history, 15, EW)]
    prev = history[:-5]
    f.append(_rate(history, 5) - _rate(prev, 5) if len(prev) else 0.0)
    f.append(float(min(h, 15)))
    return np.asarray(f)


def target(counts: np.ndarray, m: int) -> float:
    """Actual arrivals in minutes m .. m+HORIZON-1, as vehicles/hour."""
    return float(counts[m:m + HORIZON].sum()) * MINUTE / HORIZON


def true_rate(sc: Scenario, m: int) -> float:
    """The demand rate the scenario was generated with, averaged over the next HORIZON minutes.

    Not available to a real predictor: actual counts scatter randomly around it, so the error
    of a 'prediction' equal to this rate is the part of the error no model can remove.
    """
    lo, hi = m * MINUTE, (m + HORIZON) * MINUTE
    total, start = 0.0, 0
    for seconds, rates in sc.profile:
        overlap = max(0, min(hi, start + seconds) - max(lo, start))
        total += overlap * sum(rates)
        start += seconds
    return total / (hi - lo)


def dataset(scenario_list):
    """X, y and bookkeeping for every minute m = 1 .. (last minute that has a full horizon ahead)."""
    X, y, group, minute, oracle, names = [], [], [], [], [], []
    for g, sc in enumerate(scenario_list):
        c = counts_per_minute(sc)
        for m in range(1, len(c) - HORIZON + 1):
            X.append(features(c[:m]))
            y.append(target(c, m))
            group.append(g)
            minute.append(m)
            oracle.append(true_rate(sc, m))
            names.append(sc.name)
    return {"X": np.asarray(X), "y": np.asarray(y), "group": np.asarray(group),
            "minute": np.asarray(minute), "oracle": np.asarray(oracle), "scenario": np.asarray(names)}


# ---- predictors ----------------------------------------------------------------------------------

class Persistence:
    """Baseline: the next 5 minutes will be like the last 5 minutes."""
    name = "persistence"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X)[:, PERSISTENCE_FEATURE]


# Three different kinds of single model, so that their errors differ:
#   ridge  global linear trend of the features
#   knn    average of the most similar past situations (local, no formula)
#   tree   piecewise-constant rules learned by splitting the features
SINGLE_MODELS = {
    "ridge": (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1, 10, 100, 1000]}),
    "knn": (make_pipeline(StandardScaler(), KNeighborsRegressor()),
            {"kneighborsregressor__n_neighbors": [5, 10, 20, 40, 80, 160]}),
    "tree": (DecisionTreeRegressor(random_state=0),
             {"max_depth": [3, 4, 6, 8, 10], "min_samples_leaf": [5, 20, 50, 100]}),
}


class Average:
    """Ensemble by averaging: the mean of the members' predictions (equal weights)."""
    name = "average"

    def __init__(self, members):
        self.members = members

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members.values()], axis=0)


class Stacking:
    """Ensemble by stacking: a linear meta-model combines the members' predictions.

    The meta-model is fitted on out-of-fold predictions (each training hour predicted by
    members that never saw it), so it learns how much to trust each member on new data
    rather than on data it memorised. Weights are constrained to be >= 0, which keeps
    them readable as 'how much of each member'.
    """
    name = "stacking"

    def __init__(self, members, meta):
        self.members, self.meta = members, meta

    def predict(self, X):
        return self.meta.predict(np.column_stack([m.predict(X) for m in self.members.values()]))

    def weights(self):
        return dict(zip(self.members, self.meta.coef_)), float(self.meta.intercept_)


def fit_all(data, log=print):
    """Tune and fit every predictor on `data` (the PRED_TRAIN set). Returns (predictors, info).

    Hyper-parameters are chosen by 5-fold cross-validation in which the folds are whole
    hours (GroupKFold), so neighbouring minutes of one hour never sit on both sides of a split.
    """
    X, y, groups = data["X"], data["y"], data["group"]
    cv = GroupKFold(n_splits=FOLDS)
    members, oof, info = {}, {}, {"cv_mae": {}, "params": {}}
    for name, (model, grid) in SINGLE_MODELS.items():
        search = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error")
        search.fit(X, y, groups=groups)
        members[name] = search.best_estimator_
        info["params"][name] = search.best_params_
        oof[name] = cross_val_predict(clone(search.best_estimator_), X, y, groups=groups, cv=cv)
        info["cv_mae"][name] = float(np.mean(np.abs(oof[name] - y)))
        log(f"  {name:8s} best {search.best_params_}  CV MAE {info['cv_mae'][name]:.1f} veh/h")

    Z = np.column_stack([oof[n] for n in members])
    meta = LinearRegression(positive=True).fit(Z, y)
    # Honest CV score for stacking: the meta-model is itself cross-validated on the out-of-fold predictions.
    stack_oof = cross_val_predict(LinearRegression(positive=True), Z, y, groups=groups, cv=cv)
    avg_oof = Z.mean(axis=1)
    persistence_oof = Persistence().predict(X)
    info["cv_mae"]["average"] = float(np.mean(np.abs(avg_oof - y)))
    info["cv_mae"]["stacking"] = float(np.mean(np.abs(stack_oof - y)))
    info["cv_mae"]["persistence"] = float(np.mean(np.abs(persistence_oof - y)))

    forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=info["params"]["tree"]["min_samples_leaf"],
                                   max_features=0.5, random_state=0, n_jobs=-1)
    forest_oof = cross_val_predict(clone(forest), X, y, groups=groups, cv=cv)
    info["cv_mae"]["random-forest"] = float(np.mean(np.abs(forest_oof - y)))
    forest.fit(X, y)
    forest.n_jobs = 1  # it predicts one row at a time inside the controller
    forest.name = "random-forest"

    predictors = {"persistence": Persistence(), **members, "average": Average(members),
                  "stacking": Stacking(members, meta), "random-forest": forest}
    w, b = predictors["stacking"].weights()
    info["stacking_weights"], info["stacking_intercept"] = w, b
    log("  stacking weights " + ", ".join(f"{k} {v:.2f}" for k, v in w.items()) + f", intercept {b:.0f}")
    for k in ("average", "stacking", "random-forest", "persistence"):
        log(f"  {k:13s} CV MAE {info['cv_mae'][k]:.1f} veh/h")
    return predictors, info

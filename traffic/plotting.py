"""Shared figure style: every method keeps the same colour and line style in every chart."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # write image files; no window needed
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Colour follows the method, never its rank, so figures stay comparable across parts.
METHOD_STYLE = {
    "fixed-time": {"color": "#2a78d6", "linestyle": "-", "label": "Fixed-time (baseline)"},
    "ga-fixed-time": {"color": "#eb6834", "linestyle": "-", "label": "GA-optimised fixed-time"},
    "gp-adaptive": {"color": "#1baf7a", "linestyle": "-", "label": "GP adaptive rules"},
    # context series are grey so they never compete with the methods being built
    "sumo-actuated": {"color": TEXT_SECONDARY, "linestyle": "--", "label": "SUMO actuated (reference)"},
    "random-search": {"color": MUTED, "linestyle": ":", "label": "Random search (same budget)"},
    "hybrid": {"color": "#6a4ce2", "linestyle": "-", "label": "Forecast-switched GP/GA (ensemble)"},
}
ENSEMBLE_COLOR = "#6a4ce2"  # Part 4: the ensembles; their single-model members are grey


def style(method: str) -> dict:
    return METHOD_STYLE.get(method, {"color": MUTED, "linestyle": ":", "label": method})


def apply_theme():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": TEXT_SECONDARY,
        "ytick.labelcolor": TEXT_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "text.color": TEXT,
        "lines.linewidth": 1.6,
    })


def plot_queue_timelines(series, scenarios, path, smooth_s=60):
    """Small multiples: one panel per scenario, total stopped vehicles over time per method.

    series: {(method, scenario name): timeseries DataFrame from simulation.run(record=True)}
    """
    apply_theme()
    methods = list(dict.fromkeys(m for m, _ in series))
    cols = 3
    rows = -(-len(scenarios) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows), sharex=True, sharey=True)
    for i, (ax, sc) in enumerate(zip(axes.flat, scenarios)):
        for method in methods:
            ts = series.get((method, sc.name))
            if ts is None:
                continue
            total = ts.filter(like="queue_").sum(axis=1) + ts["waiting_to_enter"]
            smooth = total.rolling(smooth_s, min_periods=1).mean()
            st = style(method)
            ax.plot(ts["t"] / 60, smooth, color=st["color"], linestyle=st["linestyle"], label=st["label"])
        ax.axvline(sc.duration / 60, color=AXIS, linewidth=0.8)
        ax.set_title(f"{sc.name}  ({sc.mean_demand:.0f} veh/h)", loc="left")
        if i % cols == 0:
            ax.set_ylabel("Stopped vehicles (1-min avg)")
        if i >= (rows - 1) * cols:
            ax.set_xlabel("Time (min)  |  line = end of demand")
    for ax in list(axes.flat)[len(scenarios):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ga_convergence(ga_runs, random_runs, baseline_cost, path):
    """Best training cost found so far against distinct plans simulated, for each GA run."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for runs, method in ((random_runs, "random-search"), (ga_runs, "ga-fixed-time")):
        st = style(method)
        for i, run in enumerate(runs):
            h = run["history"]
            ax.plot([r["unique_evals"] for r in h], [r["best_so_far"] for r in h],
                    color=st["color"], linestyle=st["linestyle"], alpha=0.9,
                    label=st["label"] if i == 0 else None)
    st = style("fixed-time")
    ax.axhline(baseline_cost, color=st["color"], linewidth=1.2, linestyle="--", label="Fixed-time baseline plan")
    ax.set_xlabel("Distinct plans simulated (each = 3 training simulations)")
    ax.set_ylabel("Best training cost so far (s, lower is better)")
    ax.set_title("GA convergence on the training scenarios", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_method_bars(table, scenario_names, methods, ylabel, path, title):
    """Grouped bars: one group per scenario, one bar per method.

    table: DataFrame indexed by scenario with one column per method.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    n = len(methods)
    width = 0.8 / n
    x = range(len(scenario_names))
    for j, method in enumerate(methods):
        st = style(method)
        ax.bar([i - 0.4 + width * (j + 0.5) for i in x], [table.loc[s, method] for s in scenario_names],
               width=width, color=st["color"], edgecolor=SURFACE, linewidth=1.5, label=st["label"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(scenario_names)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", ncol=min(n, 3))
    ax.margins(y=0.25 if n > 3 else 0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gp_convergence(gp_runs, random_runs, references, path, ylim=None):
    """Best training fitness found so far against distinct programs simulated.

    references: {method key: training cost of a fixed reference}, drawn as dashed lines.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for runs, method in ((random_runs, "random-search"), (gp_runs, "gp-adaptive")):
        st = style(method)
        label = "Random programs (same budget)" if method == "random-search" else st["label"]
        for i, run in enumerate(runs):
            h = run["history"]
            ax.plot([r["unique_evals"] for r in h], [r["best_so_far"] for r in h],
                    color=st["color"], linestyle=st["linestyle"], alpha=0.9, label=label if i == 0 else None)
    for method, value in references.items():
        st = style(method)
        ax.axhline(value, color=st["color"], linewidth=1.2, linestyle="--", label=st["label"] + ": training cost")
    ax.set_xlabel("Distinct programs simulated (each = 3 training simulations)")
    ax.set_ylabel("Best training fitness so far (s, lower is better)")
    ax.set_title("GP convergence on the training scenarios", loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_green_share(bins_min, series, demand_share, path, title):
    """Share of green time given to the north-south road in each time bin.

    series: {method key: list of shares (one per bin)}; demand_share: share of arriving vehicles
    that use the north-south road in each bin.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.step(bins_min, demand_share, where="post", color=MUTED, linestyle=":", linewidth=1.8,
            label="Share of arriving vehicles on north-south")
    for method, shares in series.items():
        st = style(method)
        ax.step(bins_min, shares, where="post", color=st["color"], linestyle=st["linestyle"], label=st["label"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("North-south share")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_prediction_errors(rows, floor, path, title):
    """Horizontal bars of prediction error. rows: [(label, value, kind)], kind in baseline/single/ensemble.

    Ensembles are drawn in the ensemble colour and their members in grey, so the comparison the
    figure is about (ensemble against its own components) stands out.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.3))
    colors = {"baseline": AXIS, "single": MUTED, "ensemble": ENSEMBLE_COLOR}
    y = list(range(len(rows)))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[colors[r[2]] for r in rows], height=0.62, edgecolor=SURFACE, linewidth=2)
    for yi, (label, value, _) in zip(y, rows):
        ax.text(value + 2, yi, f"{value:.0f}", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(floor, color=TEXT_SECONDARY, linestyle="--", linewidth=1.1)
    ax.text(floor, len(rows) - 0.35, f"  noise floor {floor:.0f}\n  (knows the true demand rate)", fontsize=8,
            color=TEXT_SECONDARY, va="top")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Mean absolute error on the TEST hours (veh/h, lower is better)")
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forecasts(panels, threshold, path):
    """Small multiples, one per TEST scenario: forecast against what actually arrived.

    panels: [(title, minutes, actual, true_rate, forecast, ga_intervals_min)]
    """
    apply_theme()
    cols = 3
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.1 * rows), sharex=True, sharey=True)
    for i, (ax, (title, minutes, actual, true, forecast, ga_spans)) in enumerate(zip(axes.flat, panels)):
        for lo, hi in ga_spans:
            ax.axvspan(lo, hi, color=ENSEMBLE_COLOR, alpha=0.10, linewidth=0)
        ax.plot(minutes, actual, color=MUTED, linewidth=1.0, label="Actual arrivals, next 5 min")
        ax.step(minutes, true, where="post", color=TEXT_SECONDARY, linestyle=":", linewidth=1.4,
                label="True demand rate (unknown to the model)")
        ax.plot(minutes, forecast, color=ENSEMBLE_COLOR, label="Ensemble forecast (stacking)")
        ax.axhline(threshold, color=TEXT, linestyle="--", linewidth=0.9, label=f"Switch threshold ({threshold:.0f} veh/h)")
        ax.set_title(title, loc="left")
        if i % cols == 0:
            ax.set_ylabel("Vehicles per hour")
        if i >= (rows - 1) * cols:
            ax.set_xlabel("Time (min)  |  shaded = GA plan in use")
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_threshold(thresholds, costs, references, chosen, path):
    """Training cost of the forecast-switched controller for each switching threshold."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    st = style("hybrid")
    ax.plot(thresholds, costs, color=st["color"], marker="o", markersize=5, label=st["label"])
    for method, value in references.items():
        s = style(method)
        ax.axhline(value, color=s["color"], linestyle="--", linewidth=1.1, label=s["label"] + " alone")
    ax.plot([chosen[0]], [chosen[1]], marker="o", markersize=10, markerfacecolor="none",
            markeredgecolor=TEXT, linewidth=0)
    ax.annotate(f"chosen: {chosen[0]:.0f} veh/h", chosen, textcoords="offset points", xytext=(10, -3),
                ha="left", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlabel("Switch to the GA plan when the forecast is at least ... (veh/h, all approaches)")
    ax.set_ylabel("Training cost (s, lower is better)")
    ax.set_title("Choosing the switching threshold on the TRAIN scenarios", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_load_sweep(table, methods, path, title):
    """Average wait against total demand, one line per method (mean over seeds, band = min to max).

    table: DataFrame with columns demand, controller, mean, min, max.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for method in methods:
        d = table[table.controller == method].sort_values("demand")
        st = style(method)
        ax.fill_between(d["demand"], d["min"], d["max"], color=st["color"], alpha=0.12, linewidth=0)
        ax.plot(d["demand"], d["mean"], color=st["color"], linestyle=st["linestyle"], marker="o", markersize=4,
                label=st["label"])
    ax.set_xlabel("Total demand, all four approaches (veh/h)")
    ax.set_ylabel("Average wait per vehicle (s)")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metric_panels(means, methods, panels, path, title):
    """Small multiples: one panel per metric, one bar per method (mean over the TEST scenarios).

    means: DataFrame indexed by method; panels: [(column, axis label)].
    """
    apply_theme()
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.6))
    for ax, (col, label) in zip(axes, panels):
        vals = [means.loc[m, col] for m in methods]
        ax.bar(range(len(methods)), vals, color=[style(m)["color"] for m in methods], width=0.7,
               edgecolor=SURFACE, linewidth=1.5)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT_SECONDARY)
        ax.set_xticks([])
        ax.set_title(label, loc="left", fontsize=9)
        ax.margins(y=0.15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=style(m)["color"]) for m in methods]
    fig.legend(handles, [style(m)["label"] for m in methods], loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)

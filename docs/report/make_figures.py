"""
Draw the figures of the final report from the committed results, into docs/report/figures/.

    python docs/report/make_figures.py [--results results]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from hybopt.benchmarks.functions import get_function
from hybopt.methods.tanh import evaluate, tanh_pieces

REPO = Path(__file__).resolve().parents[2]
FIGURES = Path(__file__).resolve().parent / "figures"
FUNCTIONS = ["peaks", "ackley", "himmelblau"]
TITLES = {"peaks": "Peaks", "ackley": "Ackley", "himmelblau": "Himmelblau"}
TEXT_WIDTH_IN = 6.5
TIME_LIMIT_S = 3000
EXTENDED_LIMIT_S = 36000

# Validated categorical slots (blue, orange, aqua) and a neutral ink
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GRID = "#191919", "#d9d9d9"
# ReLU methods: hue is the bound type (interval / OBBT), the dash marks the scaled network
RELU_STYLES = {
    "relu.bigm_ia": ("R1 interval", BLUE, "-"),
    "relu.bigm_scaled": ("R3 interval, scaled", BLUE, "--"),
    "relu.bigm_obbt": ("R2 OBBT", ORANGE, "-"),
    "relu.bigm_scaled_obbt": ("R5 OBBT, scaled", ORANGE, "--"),
}
DEPTH_SHADES = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]  # one hue, light to dark

plt.rcParams.update(
    {
        # Computer Modern, as in the report's text; tick labels go through mathtext for the minus
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": "#808080",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.4,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def read_results(results: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(results.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no result files match {results / pattern}")
    return pd.concat(pd.read_csv(path) for path in paths)


def benchmark_functions() -> plt.Figure:
    """Contours of the three test functions over their domains, with the known minimizers."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 1.75), layout="constrained")
    for axis, name in zip(axes, FUNCTIONS):
        function = get_function(name)
        x1, x2 = np.meshgrid(
            np.linspace(function.lower_bound[0], function.upper_bound[0], 300),
            np.linspace(function.lower_bound[1], function.upper_bound[1], 300),
        )
        values = function(np.column_stack([x1.ravel(), x2.ravel()])).reshape(x1.shape)
        # quantile levels show the structure of Himmelblau, whose range is dominated by the corners
        levels = np.unique(np.quantile(values, np.linspace(0, 1, 16)))
        axis.contourf(x1, x2, values, levels=levels, cmap="Blues")
        axis.contour(x1, x2, values, levels=levels, colors="white", linewidths=0.3)
        minimizers = np.array(function.x_min)
        axis.plot(minimizers[:, 0], minimizers[:, 1], "x", color=ORANGE, markersize=6, mew=1.6)
        axis.set_title(f"{TITLES[name]}, min $= {function.function_min:g}$")
        axis.set_xlabel("$x_1$")
        axis.set_aspect("equal")
        axis.grid(False)
    axes[0].set_ylabel("$x_2$")
    return fig


def relu_runtime(results: Path) -> plt.Figure:
    """Networks solved to optimality against time, and the median big-M by depth, per method."""
    relu = read_results(results, "*/relu/*.csv")
    relu["total_seconds"] = relu.solve_seconds + relu.build_seconds
    fig, (solved, big_m) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.05), layout="constrained")
    times = np.logspace(-3, np.log10(TIME_LIMIT_S), 400)
    for method, (label, color, dash) in RELU_STYLES.items():
        rows = relu[relu.method == method]
        finished = np.sort(rows.total_seconds[rows.status == "optimal"])
        solved.step(
            times,
            np.searchsorted(finished, times, side="right"),
            where="post",
            color=color,
            linestyle=dash,
            label=label,
        )
        medians = rows.groupby("depth").mean_big_m.median()
        big_m.plot(
            medians.index,
            medians.to_numpy(),
            color=color,
            linestyle=dash,
            marker="o",
            markersize=4,
            label=label,
        )
    solved.set_xscale("log")
    solved.set_xlim(times[0], TIME_LIMIT_S)
    solved.set_ylim(0, 61)
    solved.axhline(60, color=INK, linewidth=0.6, linestyle=":")
    solved.set_xlabel("time incl. bound tightening and scaling (s)")
    solved.set_ylabel("networks solved (of 60)")
    solved.set_title("(a) solved to optimality within a time")
    solved.legend(loc="upper left")
    big_m.set_yscale("log")
    big_m.set_yticks([3, 5, 10, 20, 40], labels=["3", "5", "10", "20", "40"])
    big_m.yaxis.set_minor_formatter(NullFormatter())
    big_m.set_xticks([1, 2, 3, 4])
    big_m.set_xlabel("hidden layers $K$")
    big_m.set_ylabel(r"median of mean $\max(-L, U)$")
    big_m.set_title("(b) big-M coefficients of unstable neurons")
    return fig


def tanh_pq(results: Path) -> plt.Figure:
    """The quadratic enclosure of tanh, and tanh.pq networks solved against time by depth."""
    fig, (band, solved) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.05), layout="constrained")
    pieces = tanh_pieces(-3.0, 3.0, tol=0.2)
    for piece in pieces:
        x = np.linspace(piece.a, piece.b, 200)
        lower, upper = evaluate(piece.lower, x), evaluate(piece.upper, x)
        band.fill_between(x, lower, upper, color=BLUE, alpha=0.25, linewidth=0)
        band.plot(x, upper, color=BLUE, linewidth=1)
        band.plot(x, lower, color=ORANGE, linewidth=1)
    for point in [piece.a for piece in pieces] + [pieces[-1].b]:
        band.axvline(point, color="#808080", linestyle=":", linewidth=0.6)
    x = np.linspace(-3.0, 3.0, 600)
    band.plot(x, np.tanh(x), color=INK, linewidth=1.0, label=r"$\tanh$")
    band.plot([], [], color=BLUE, label=r"$q_{\mathrm{up}}$ (concave)")
    band.plot([], [], color=ORANGE, label=r"$q_{\mathrm{lo}}$ (convex)")
    band.legend(loc="upper left")
    band.set_xlabel("pre-activation $z$")
    band.set_title(f"(a) enclosure with {len(pieces)} pieces, tol $=0.2$")

    short = read_results(results, "*/tanh/pq.csv").set_index("network")
    extended = read_results(results, "extended/*/tanh/pq.csv").set_index("network")
    finish = short.solve_seconds.where(short.status == "optimal")
    rerun = extended.solve_seconds.where(extended.status == "optimal")
    finish = finish.fillna(rerun.reindex(finish.index))
    times = np.logspace(-1, np.log10(EXTENDED_LIMIT_S), 400)
    for depth, shade in zip(range(1, 5), DEPTH_SHADES):
        finished = np.sort(finish[short.depth == depth].dropna())
        solved.step(
            times,
            np.searchsorted(finished, times, side="right"),
            where="post",
            color=shade,
            label=f"$K={depth}$",
        )
    solved.axvline(TIME_LIMIT_S, color=INK, linestyle=":", linewidth=0.8)
    solved.text(TIME_LIMIT_S * 1.15, 10.0, "3000 s", fontsize=7, color=INK)
    solved.set_xscale("log")
    solved.set_xlim(times[0], EXTENDED_LIMIT_S)
    solved.set_ylim(0, 15.5)
    solved.set_yticks(range(0, 16, 3))
    solved.set_xlabel("solve time (s)")
    solved.set_ylabel("networks solved (of 15)")
    solved.set_title("(b) tanh.pq solved to optimality, by depth")
    solved.legend(loc="upper left")
    return fig


def tanh_pwl(results: Path) -> plt.Figure:
    """A coarse interpolant of tanh, and the PWL network error against the number of segments."""
    fig, (curve, error) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.05), layout="constrained")
    x = np.linspace(-3.0, 3.0, 600)
    knots = np.linspace(-3.0, 3.0, 5)
    curve.plot(x, np.tanh(x), color=INK, linewidth=1.0, label=r"$\tanh$")
    curve.plot(
        knots, np.tanh(knots), color=BLUE, marker="o", markersize=4, label="interpolant, $S=4$"
    )
    curve.fill_between(
        x, np.tanh(x), np.interp(x, knots, np.tanh(knots)), color=BLUE, alpha=0.2, linewidth=0
    )
    curve.legend(loc="upper left")
    curve.set_xlabel("pre-activation $z$")
    curve.set_title("(a) uniform knots on $[l, u] = [-3, 3]$")

    for name, color in zip(FUNCTIONS, (BLUE, ORANGE, AQUA)):
        accuracy = pd.read_csv(results / name / "tanh" / "pwl_runs" / "accuracy.csv")
        outputs = pd.read_csv(REPO / "outputs" / "tanh" / "data" / f"{name}__d0.csv")["y"]
        accuracy["relative"] = accuracy.mean_absolute_error / (outputs.max() - outputs.min())
        for _, network in accuracy.groupby("network"):
            error.plot(network.segments, network.relative, color=color, alpha=0.18, linewidth=0.6)
        medians = accuracy.groupby("segments").relative.median()
        error.plot(
            medians.index,
            medians.to_numpy(),
            color=color,
            marker="o",
            markersize=4,
            label=TITLES[name],
        )
    segments = np.array([4, 16])
    error.plot(
        segments,
        0.02 * (segments / 4.0) ** -2,
        color=INK,
        linestyle="--",
        linewidth=0.8,
        label=r"slope $-2$",
    )
    error.set_xscale("log", base=2)
    error.set_yscale("log")
    error.set_xticks([4, 8, 16], labels=["4", "8", "16"])
    error.set_xlabel("segments per neuron $S$")
    error.set_ylabel("mean abs. error / output range")
    error.set_title("(b) error of the PWL network, 60 networks")
    # outside the axes: the 60 network lines fill every corner
    error.legend(title="median", loc="center left", bbox_to_anchor=(1.0, 0.5))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO / "results")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    figures = {
        "functions": benchmark_functions(),
        "relu_runtime": relu_runtime(args.results),
        "tanh_pq": tanh_pq(args.results),
        "tanh_pwl": tanh_pwl(args.results),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.pdf")
        print(f"wrote {FIGURES / name}.pdf")


if __name__ == "__main__":
    main()

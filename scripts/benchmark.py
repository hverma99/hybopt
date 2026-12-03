"""Stage 3: runtime study of the embedding methods (issue #14).

For every trained network in the config's ``models`` folder, every method and every Gurobi seed,
embed the network with the method, minimize its output over the input box with Gurobi, and record
one row: status, objective, best bound, gap, solve time, model size, the LP relaxation bound and
neuron statistics.

Results are organized by benchmark (the data a network was trained on, e.g. peaks), activation and
method, with one CSV per method:

    <output>/<benchmark>/<activation>/<method>.csv      one row per (network, Gurobi seed)
    <output>/<benchmark>/<activation>/protocol.json

where <method> is the registry key without its activation prefix (relu.bigm_ia -> bigm_ia.csv).

Results survive interruptions. Each finished run is added to its CSV at once (the CSV is written to
a temporary file, then renamed, so a crash never leaves half a file). Rerunning the same command
skips the runs that are done. A run during which the computer slept (lid closed) is not recorded,
because its wall time includes the sleep; it is solved again.

protocol.json holds the settings, Gurobi version and git commit of the last invocation that solved
something in that folder. Rerunning with different settings into a folder is refused unless --force
is given; the finished runs are then kept, and the protocol is overwritten once new runs are added.

Usage: python scripts/benchmark.py configs/benchmark_relu.yaml
           [--output results] [--networks peaks__relu__h1x10__t0 ...] [--force]
"""

import argparse
import json
import logging
import os
import platform
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import gurobipy
import numpy as np
import pandas as pd
import pyomo.environ as pyo
import yaml

from hybopt.bounds import interval_bounds, obbt_bounds
from hybopt.embed import embed
from hybopt.methods.relu import scale_relu
from hybopt.net import FeedForwardNet

log = logging.getLogger("benchmark")

# Methods whose big-M bounds are known here, for the neuron statistics; others get NaN statistics.
METHOD_BOUNDS = {
    "relu.bigm_ia": interval_bounds,
    "relu.bigm_obbt": obbt_bounds,
    "relu.bigm_scaled": lambda net: interval_bounds(scale_relu(net)),
    "relu.bigm_scaled_obbt": lambda net: obbt_bounds(scale_relu(net)),
}
SLEEP_TOLERANCE = 5.0  # seconds of wall time not seen by the awake clock before a run is redone
STATUS = {
    gurobipy.GRB.OPTIMAL: "optimal",
    gurobipy.GRB.TIME_LIMIT: "time_limit",
    gurobipy.GRB.INFEASIBLE: "infeasible",
    gurobipy.GRB.INTERRUPTED: "interrupted",
}


def awake_seconds() -> float:
    """
    A clock that stops while the computer sleeps (macOS: CLOCK_UPTIME_RAW; time.monotonic keeps
    counting during sleep there). Elsewhere falls back to time.monotonic.
    """
    if hasattr(time, "CLOCK_UPTIME_RAW"):
        return time.clock_gettime(time.CLOCK_UPTIME_RAW)
    return time.monotonic()


def wall_seconds() -> float:
    """Wall-clock time, which keeps running while the computer sleeps."""
    return time.time()


def results_folder(output: Path, network: str) -> Path:
    """<output>/<benchmark>/<activation>/ for a network named <benchmark>__<activation>__..."""
    benchmark, activation, *_ = network.split("__")
    return output / benchmark / activation


def results_path(output: Path, network: str, method: str) -> Path:
    """<output>/<benchmark>/<activation>/<method key without the activation prefix>.csv"""
    return results_folder(output, network) / f"{method.split('.', 1)[-1]}.csv"


def read_results(path: Path) -> pd.DataFrame:
    """The rows of a method's CSV (empty if it does not exist yet)."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def add_row(path: Path, row: dict) -> pd.DataFrame:
    """Add one run to a method's CSV, sorted by network size, network and seed."""
    frame = pd.DataFrame([*read_results(path).to_dict("records"), row])
    frame = frame.sort_values(["depth", "width", "network", "gurobi_seed"], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, frame.to_csv(index=False))
    return frame


def write_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so that a reader sees either the old file or the whole new one."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cpu_name() -> str:
    """The processor model (no host name, which identifies the machine and its network)."""
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or "unknown"


def protocol(config: dict) -> dict:
    """The settings that make runs comparable; stored in protocol.json."""
    return {
        "models": config["models"],
        "time_limit": config["time_limit"],
        "threads": config["threads"],
        "solver": "gurobi_persistent",
        "gurobi_version": ".".join(map(str, gurobipy.gurobi.version())),
        "other_gurobi_parameters": "defaults",
    }


def neuron_statistics(net: FeedForwardNet, method: str) -> dict:
    """Stable neurons and big-M size from the method's bounds, where the method is known here."""
    bounds_of = METHOD_BOUNDS.get(method)
    if bounds_of is None:
        return {"n_stably_active": np.nan, "n_stably_inactive": np.nan, "mean_big_m": np.nan}
    hidden = bounds_of(net)[:-1]
    lower = np.concatenate([lo for lo, _ in hidden])
    upper = np.concatenate([up for _, up in hidden])
    unstable = (lower < 0) & (upper > 0)
    return {
        "n_stably_active": int(np.sum(lower >= 0)),
        "n_stably_inactive": int(np.sum(upper <= 0)),
        "mean_big_m": float(np.maximum(-lower, upper)[unstable].mean()) if unstable.any() else 0.0,
    }


def lp_relaxation_bound(model: pyo.ConcreteModel, threads: int) -> float:
    """The optimum of the model with every binary relaxed to [0, 1] (the root LP before cuts)."""
    relaxed = model.clone()
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(relaxed)
    optimizer = pyo.SolverFactory("gurobi_direct")
    optimizer.options["Threads"] = threads
    optimizer.options["OutputFlag"] = 0
    results = optimizer.solve(relaxed, load_solutions=False)
    if results.solver.termination_condition != pyo.TerminationCondition.optimal:
        return np.nan
    return float(results.problem.lower_bound)


def run_one(folder: Path, method: str, seed: int, config: dict) -> dict | None:
    """
    One solve; returns its row, or None if the computer slept during it (then it is solved again).
    """
    net = FeedForwardNet.load(folder)
    function, activation, architecture, train_seed = folder.name.split("__")
    depth, width = map(int, architecture[1:].split("x"))

    wall_start, awake_start = wall_seconds(), awake_seconds()
    model = pyo.ConcreteModel()
    build_start = time.perf_counter()
    model.nn = embed(net, method)
    build_seconds = time.perf_counter() - build_start
    model.objective = pyo.Objective(expr=model.nn.y[0])

    optimizer = pyo.SolverFactory("gurobi_persistent")
    optimizer.set_instance(model)
    optimizer.set_gurobi_param("TimeLimit", config["time_limit"])
    optimizer.set_gurobi_param("Threads", config["threads"])
    optimizer.set_gurobi_param("Seed", seed)
    optimizer.solve(load_solutions=False)
    attr = optimizer.get_model_attr
    if attr("Status") == gurobipy.GRB.INTERRUPTED:
        # Gurobi catches Ctrl-C and returns; stop here so the unfinished run is not recorded
        raise KeyboardInterrupt
    status = STATUS.get(attr("Status"), f"gurobi_status_{attr('Status')}")
    has_solution = attr("SolCount") > 0

    objective = x = network_value = np.nan
    if has_solution:
        inputs = [model.nn.x[0, i] for i in range(net.n_inputs)]
        optimizer.load_vars(inputs)
        x = np.array([pyo.value(v) for v in inputs])
        objective = float(attr("ObjVal"))
        network_value = float(net.predict(x)[0, 0])
    lp_bound = lp_relaxation_bound(model, config["threads"])

    slept = (wall_seconds() - wall_start) - (awake_seconds() - awake_start)
    if slept > SLEEP_TOLERANCE:
        log.warning(
            "%s %s seed %d: the computer slept %.0f s during the run; redoing it",
            folder.name,
            method,
            seed,
            slept,
        )
        return None

    return {
        "network": folder.name,
        "function": function,
        "activation": activation,
        "depth": depth,
        "width": width,
        "train_seed": int(train_seed[1:]),
        "method": method,
        "gurobi_seed": seed,
        "status": status,
        "objective": objective,
        "best_bound": float(attr("ObjBound")),
        "gap": float(attr("MIPGap")) if has_solution else np.nan,
        "solve_seconds": float(attr("Runtime")),
        "build_seconds": build_seconds,
        "nodes": float(attr("NodeCount")),
        "lp_relaxation_bound": lp_bound,
        "n_variables": int(attr("NumVars")),
        "n_constraints": int(attr("NumConstrs")),
        "n_binaries": int(attr("NumBinVars")),
        "n_hidden_neurons": sum(net.layer_sizes[1:-1]),
        **neuron_statistics(net, method),
        "x": json.dumps(x.tolist()) if has_solution else "",
        "network_value_at_x": network_value,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="e.g. configs/benchmark_relu.yaml")
    parser.add_argument(
        "--output", type=Path, default=Path("results"), help="results root (default: results)"
    )
    parser.add_argument("--networks", nargs="+", help="only these network folder names")
    parser.add_argument("--force", action="store_true", help="accept a changed protocol")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    config = yaml.safe_load(args.config.read_text())
    settings = protocol(config)

    folders = sorted(path.parent for path in Path(config["models"]).glob("*/meta.json"))
    if args.networks:
        folders = [folder for folder in folders if folder.name in args.networks]
        missing = set(args.networks) - {folder.name for folder in folders}
        if missing:
            raise SystemExit(f"networks not found in {config['models']}: {sorted(missing)}")

    def size(folder: Path):
        _, _, architecture, _ = folder.name.split("__")
        depth, width = map(int, architecture[1:].split("x"))
        return depth * width, depth, folder.name

    todo = [
        (folder, method, seed)
        for folder in sorted(folders, key=size)  # small networks first, so results come early
        for method in config["methods"]
        for seed in config["seeds"]
    ]
    done = set()
    for path in {results_path(args.output, folder.name, method) for folder, method, _ in todo}:
        frame = read_results(path)
        if not frame.empty:
            done |= set(zip(frame["network"], frame["method"], frame["gurobi_seed"], strict=True))
    remaining = [(f, m, s) for f, m, s in todo if (f.name, m, s) not in done]
    log.info(
        "%d runs in total, %d done, %d to go", len(todo), len(todo) - len(remaining), len(remaining)
    )

    # every results folder of this invocation must have the same settings; those that get new
    # runs record this invocation's protocol
    touched = {results_folder(args.output, folder.name) for folder, _, _ in todo}
    for results in sorted(touched):
        protocol_path = results / "protocol.json"
        if protocol_path.exists():
            saved = json.loads(protocol_path.read_text())
            if saved["settings"] != settings and not args.force:
                raise SystemExit(
                    f"{protocol_path} has different settings {saved['settings']}; use a new "
                    "--output or rerun with --force"
                )
    for results in sorted({results_folder(args.output, folder.name) for folder, _, _ in remaining}):
        results.mkdir(parents=True, exist_ok=True)
        write_atomically(
            results / "protocol.json",
            json.dumps(
                {
                    "settings": settings,
                    "config": config,
                    "git_commit": git_commit(),
                    "machine": f"{cpu_name()} ({platform.machine()}, {os.cpu_count()} cores)",
                    "python": platform.python_version(),
                },
                indent=2,
            ),
        )

    for count, (folder, method, seed) in enumerate(remaining, start=1):
        row = None
        while row is None:
            row = run_one(folder, method, seed, config)
        add_row(results_path(args.output, folder.name, method), row)
        log.info(
            "[%d/%d] %s %s seed %d: %s, objective %.6g, bound %.6g, %.1f s",
            count,
            len(remaining),
            folder.name,
            method,
            seed,
            row["status"],
            row["objective"],
            row["best_bound"],
            row["solve_seconds"],
        )
    log.info("all %d runs done; results in %s", len(todo), args.output)


if __name__ == "__main__":
    main()

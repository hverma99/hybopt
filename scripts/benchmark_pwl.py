"""Minimize saved tanh networks with both PWL encodings."""

import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import pyomo.environ as pyo
from pyomo.common.errors import ApplicationError

from hybopt.benchmarks.functions import get_function
from hybopt.embed import embed
from hybopt.net import FeedForwardNet


def solve(folder, method, solver, segments=8):
    net = FeedForwardNet.load(folder)
    model = pyo.ConcreteModel()
    model.nn = embed(net, "tanh.pwl", representation=method, segments=segments)
    model.obj = pyo.Objective(expr=model.nn.y[0])
    start = monotonic()
    result = solver.solve(model, options={"TimeLimit": 3000, "Threads": 2}, load_solutions=False)
    row = dict(
        status=str(result.solver.termination_condition),
        seconds=monotonic() - start,
        lower_bound=result.problem.lower_bound,
        upper_bound=result.problem.upper_bound,
    )
    if len(result.solution):
        model.solutions.load_from(result)
        x = [pyo.value(model.nn.x[0, i]) for i in range(net.n_inputs)]
        name = json.loads((folder / "meta.json").read_text())["config"]["function"]
        row.update(
            x=json.dumps(x),
            objective=pyo.value(model.obj),
            nn_output=net.predict(x).item(),
            benchmark_output=get_function(name)(x).item(),
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=8)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "outputs"
    solver = pyo.SolverFactory("gurobi")
    fields = (
        "network",
        "method",
        "segments",
        "status",
        "seconds",
        "lower_bound",
        "upper_bound",
        "x",
        "objective",
        "nn_output",
        "benchmark_output",
        "error",
    )
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        failures = 0
        for path in sorted(root.glob("tanh/models/*/model.pt")):
            for method in ("DCC", "SOS2"):
                row = dict(network=path.parent.name, method=method, segments=args.segments)
                try:
                    row.update(solve(path.parent, method, solver, args.segments))
                except (ApplicationError, OSError, RuntimeError, ValueError) as exc:
                    row.update(status="error", error=str(exc))
                    failures += 1
                writer.writerow(row)
                stream.flush()
    if failures:
        raise SystemExit(f"{failures} solve errors recorded in {args.output}")


if __name__ == "__main__":
    main()

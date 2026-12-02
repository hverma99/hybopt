import csv
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pyomo.environ as pyo
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/benchmark_pwl.py"
FOLDER = ROOT / "outputs/tanh/models/peaks__tanh__h1x10__t0"


@pytest.mark.parametrize("fail", [False, True])
def test_pwl_benchmark_cli(tmp_path, monkeypatch, fail):
    output = tmp_path / "results.csv"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(output)])
    real_glob = Path.glob

    def one_network(path, pattern):
        if pattern == "tanh/models/*/model.pt":
            return iter([FOLDER / "model.pt"])
        return real_glob(path, pattern)

    monkeypatch.setattr(Path, "glob", one_network)
    highs = pyo.SolverFactory("appsi_highs")

    def solve(model, options, load_solutions):
        assert options == {"TimeLimit": 3000, "Threads": 2}
        assert not load_solutions
        if fail:
            raise RuntimeError("solver unavailable")
        if list(model.component_data_objects(pyo.SOSConstraint)):
            return SimpleNamespace(
                solver=SimpleNamespace(termination_condition="maxTimeLimit"),
                problem=SimpleNamespace(lower_bound=-9, upper_bound=float("inf")),
                solution=[],
            )
        return highs.solve(model, load_solutions=False)

    monkeypatch.setattr(pyo, "SolverFactory", lambda name: SimpleNamespace(solve=solve))
    if fail:
        with pytest.raises(SystemExit, match="2 solve errors"):
            runpy.run_path(str(SCRIPT), run_name="__main__")
    else:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["method"] for row in rows] == ["DCC", "SOS2"]
    if fail:
        assert all(row["error"] == "solver unavailable" for row in rows)
    else:
        assert rows[0]["status"] == "optimal"
        assert rows[0]["nn_output"]
        assert rows[1]["status"] == "maxTimeLimit"
        assert not rows[1]["objective"]

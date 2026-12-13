"""scripts/benchmark.py on small saved networks: results, resuming, protocol and sleep checks;
the layout of the committed results."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyomo.environ as pyo
import pytest
import yaml

from hybopt.net import FeedForwardNet

pytestmark = pytest.mark.gurobi  # scripts/benchmark.py imports gurobipy and solves with Gurobi

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "benchmark.py"
NETWORKS = ["peaks__relu__h1x10__t0", "himmelblau__relu__h1x10__t0"]
RELU_METHODS = ["relu.bigm_ia", "relu.bigm_obbt", "relu.bigm_scaled", "relu.bigm_scaled_obbt"]
CONFIG = {
    "models": str(ROOT / "outputs/relu/models"),
    "methods": RELU_METHODS,
    "time_limit": 60,
    "threads": 1,
    "seeds": [0],
}


def read_all(output: Path) -> pd.DataFrame:
    """Every method's CSV under a results root, as one frame."""
    return pd.concat([pd.read_csv(path) for path in sorted(output.glob("*/*/*.csv"))])


def load_script():
    spec = importlib.util.spec_from_file_location("benchmark_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(config_path: Path, output: Path, *extra, check=True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(config_path), "--output", str(output), *extra],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        raise AssertionError(result.stderr[-3000:])
    return result


@pytest.fixture
def config_path(tmp_path) -> Path:
    path = tmp_path / "benchmark.yaml"
    path.write_text(yaml.safe_dump(CONFIG))
    return path


@pytest.mark.slow
def test_records_one_row_per_network_method_and_seed(config_path, tmp_path):
    output = tmp_path / "study"
    run(config_path, output, "--networks", *NETWORKS)
    # results/<benchmark>/<activation>/<method>.csv
    csvs = {path.relative_to(output).as_posix() for path in output.glob("*/*/*.csv")}
    methods = [method.split(".")[1] for method in RELU_METHODS]
    assert csvs == {f"{b}/relu/{m}.csv" for b in ("peaks", "himmelblau") for m in methods}
    results = read_all(output)
    assert len(results) == 8
    assert set(results["method"]) == set(RELU_METHODS)
    assert (results["status"] == "optimal").all()
    # the solver's objective is the network's value at the solution, and all methods agree, up to
    # Gurobi's default relative MIP gap of 1e-4 and its integrality tolerance
    np.testing.assert_allclose(results["objective"], results["network_value_at_x"], rtol=1e-4)
    for _, group in results.groupby("network"):
        np.testing.assert_allclose(group["objective"], group["objective"].iloc[0], rtol=1e-4)
    assert (results["lp_relaxation_bound"] <= results["objective"] + 1e-6).all()
    assert (results["n_binaries"] > 0).all() and (results["solve_seconds"] >= 0).all()
    assert results["mean_big_m"].notna().all()  # every ReLU method has its bounds in METHOD_BOUNDS
    protocol = json.loads((output / "peaks" / "relu" / "protocol.json").read_text())
    assert (output / "himmelblau" / "relu" / "protocol.json").exists()
    assert protocol["settings"]["time_limit"] == 60 and protocol["settings"]["threads"] == 1
    assert ".princeton.edu" not in protocol["machine"]  # no host name


@pytest.mark.slow
def test_rerun_skips_finished_runs(config_path, tmp_path):
    output = tmp_path / "study"
    run(config_path, output, "--networks", NETWORKS[0])
    peaks = output / "peaks" / "relu"
    first = {path.name: path.read_text() for path in peaks.iterdir()}  # the CSVs and protocol
    result = run(config_path, output, "--networks", *NETWORKS)
    assert "8 runs in total, 4 done, 4 to go" in result.stderr
    assert {path.name: path.read_text() for path in peaks.iterdir()} == first  # nothing rerun
    assert len(read_all(output)) == 8


@pytest.mark.slow
def test_changed_settings_are_refused(tmp_path):
    output = tmp_path / "study"
    first = tmp_path / "first.yaml"
    first.write_text(yaml.safe_dump({**CONFIG, "methods": ["relu.bigm_ia"]}))
    run(first, output, "--networks", NETWORKS[0])
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump({**CONFIG, "time_limit": 30}))
    result = run(changed, output, "--networks", NETWORKS[0], check=False)
    assert result.returncode != 0 and "different settings" in result.stderr
    protocol_path = output / "peaks" / "relu" / "protocol.json"
    assert json.loads(protocol_path.read_text())["settings"]["time_limit"] == 60
    # with --force the new runs are made, and the protocol records the settings they used
    run(changed, output, "--networks", NETWORKS[0], "--force")
    assert json.loads(protocol_path.read_text())["settings"]["time_limit"] == 30
    assert len(read_all(output)) == len(RELU_METHODS)


@pytest.mark.slow
def test_unknown_network(config_path, tmp_path):
    result = run(config_path, tmp_path / "study", "--networks", "no_such_net", check=False)
    assert result.returncode != 0 and "networks not found" in result.stderr


def test_a_run_during_sleep_is_not_recorded(monkeypatch):
    # the awake clock misses 60 s of wall time, as when the lid is closed during the solve
    script = load_script()
    awake = iter([0.0, 0.0])
    monkeypatch.setattr(script, "awake_seconds", lambda: next(awake))
    wall = iter([1000.0, 1060.0])
    monkeypatch.setattr(script, "wall_seconds", lambda: next(wall))
    folder = ROOT / "outputs/relu/models" / NETWORKS[0]
    assert script.run_one(folder, "relu.bigm_ia", 0, CONFIG) is None


def test_a_run_without_sleep_is_recorded(monkeypatch):
    script = load_script()
    folder = ROOT / "outputs/relu/models" / NETWORKS[0]
    row = script.run_one(folder, "relu.bigm_ia", 0, CONFIG)
    assert row["status"] == "optimal" and row["network"] == NETWORKS[0]


def test_writes_are_atomic(tmp_path):
    script = load_script()
    path = tmp_path / "row.json"
    script.write_atomically(path, "first")
    script.write_atomically(path, "second")
    assert path.read_text() == "second"
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left behind


@pytest.mark.slow
def test_runs_every_network_in_the_models_folder(tmp_path):
    models = tmp_path / "models"
    shutil.copytree(ROOT / "outputs/relu/models" / NETWORKS[0], models / NETWORKS[0])
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(yaml.safe_dump({**CONFIG, "models": str(models)}))
    run(config_path, tmp_path / "study")
    assert len(read_all(tmp_path / "study")) == len(RELU_METHODS)


def test_a_run_without_a_solution():
    # with no time to solve, Gurobi stops before finding a solution: the row has no objective
    script = load_script()
    folder = ROOT / "outputs/relu/models/ackley__relu__h3x40__t0"
    row = script.run_one(folder, "relu.bigm_ia", 0, {**CONFIG, "time_limit": 0})
    assert row["status"] == "time_limit" and row["x"] == ""
    assert np.isnan(row["objective"]) and np.isnan(row["gap"])


def test_an_interrupted_solve_stops_the_run(monkeypatch):
    # Gurobi returns after Ctrl-C with status INTERRUPTED; here an optimal solve stands in for it
    script = load_script()
    grb = SimpleNamespace(INTERRUPTED=script.gurobipy.GRB.OPTIMAL)
    monkeypatch.setattr(script, "gurobipy", SimpleNamespace(GRB=grb))
    with pytest.raises(KeyboardInterrupt):
        script.run_one(ROOT / "outputs/relu/models" / NETWORKS[0], "relu.bigm_ia", 0, CONFIG)


def test_an_infeasible_relaxation_has_no_lp_bound():
    script = load_script()
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0.0, 1.0))
    m.above_the_box = pyo.Constraint(expr=m.x >= 2.0)
    m.objective = pyo.Objective(expr=m.x)
    assert np.isnan(script.lp_relaxation_bound(m, threads=1))


def test_unknown_methods_get_no_neuron_statistics():
    script = load_script()
    net = FeedForwardNet.load(ROOT / "outputs/relu/models" / NETWORKS[0])
    statistics = script.neuron_statistics(net, "relu.not_in_method_bounds")
    assert all(np.isnan(value) for value in statistics.values())


def test_rows_are_added_in_order(tmp_path):
    script = load_script()
    path = script.results_path(tmp_path, "peaks__relu__h1x10__t0", "relu.bigm_ia")
    assert path == tmp_path / "peaks" / "relu" / "bigm_ia.csv"
    assert script.read_results(path).empty
    for depth, width in [(2, 10), (1, 20), (1, 10)]:
        row = {"network": f"h{depth}x{width}", "depth": depth, "width": width, "gurobi_seed": 0}
        script.add_row(path, {**row, "x": ""})  # "" is a run without a solution
    frame = script.read_results(path)
    assert list(zip(frame["depth"], frame["width"], strict=True)) == [(1, 10), (1, 20), (2, 10)]
    assert frame["x"].isna().all() and "nan" not in path.read_text()


def test_committed_results_match_their_folders():
    # each results/<benchmark>/<activation>/<method>.csv holds only that benchmark, activation
    # and method, once per network and seed, next to the corresponding protocol
    csvs = sorted((ROOT / "results").glob("*/*/*.csv"))
    assert csvs
    for path in csvs:
        frame = pd.read_csv(path)
        benchmark, activation = path.parent.parent.name, path.parent.name
        assert set(frame["function"]) == {benchmark} and set(frame["activation"]) == {activation}
        method = f"{activation}.{path.stem}"
        assert set(frame["method"]) == {method}
        assert not frame.duplicated(["network", "gurobi_seed"]).any()
        if path.stem.startswith("pwl_"):
            protocol = json.loads((path.parent / "pwl_protocol.json").read_text())
            assert method in protocol["config"]["methods"]
        else:
            assert (path.parent / "protocol.json").exists()


def test_awake_clock_with_and_without_an_uptime_clock(monkeypatch):
    # macOS has CLOCK_UPTIME_RAW, other systems fall back to time.monotonic; both are faked, since
    # Windows has neither CLOCK_UPTIME_RAW nor clock_gettime
    script = load_script()
    clocks = {"uptime": 2.0}
    macos = SimpleNamespace(
        CLOCK_UPTIME_RAW="uptime", clock_gettime=clocks.get, monotonic=lambda: 1.0
    )
    monkeypatch.setattr(script, "time", macos)
    assert script.awake_seconds() == 2.0
    monkeypatch.setattr(script, "time", SimpleNamespace(monotonic=lambda: 1.0))
    assert script.awake_seconds() == 1.0


def test_git_commit_outside_a_repository(monkeypatch, tmp_path):
    script = load_script()
    monkeypatch.chdir(tmp_path)
    assert script.git_commit() == "unknown"


def test_cpu_name_with_and_without_sysctl(monkeypatch):
    # sysctl gives the processor on macOS; elsewhere it is missing and platform.processor() is used
    script = load_script()
    found = subprocess.CompletedProcess([], 0, stdout="Some CPU\n")
    monkeypatch.setattr(script.subprocess, "run", lambda *args, **kwargs: found)
    assert script.cpu_name() == "Some CPU"

    def missing(*args, **kwargs):
        raise OSError("no sysctl")

    monkeypatch.setattr(script.subprocess, "run", missing)
    monkeypatch.setattr(script.platform, "processor", lambda: "")
    assert script.cpu_name() == "unknown"

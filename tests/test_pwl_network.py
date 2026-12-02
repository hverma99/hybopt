from pathlib import Path

import numpy as np
import pyomo.environ as pyo
import pytest

from hybopt.bounds import interval_bounds
from hybopt.embed import embed
from hybopt.net import FeedForwardNet


@pytest.mark.parametrize("segments", [4, 8, 16])
@pytest.mark.parametrize("encoding", ["DCC", "SOS2"])
def test_saved_tanh_network_at_fixed_input(segments, encoding):
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi unavailable")
    folder = Path(__file__).resolve().parents[1] / "outputs/tanh/models/peaks__tanh__h2x10__t0"
    net = FeedForwardNet.load(folder)
    point = np.array([0.37, -1.21])
    model = pyo.ConcreteModel()
    model.nn = embed(net, "tanh.pwl", segments=segments, representation=encoding)
    for i, value in enumerate(point):
        model.nn.x[0, i].fix(value)

    expected = point
    for weights, bias, (lower, upper) in zip(
        net.weights[:-1], net.biases[:-1], interval_bounds(net)
    ):
        affine = weights @ expected + bias
        grids = np.linspace(lower, upper, segments + 1).T
        expected = np.array([
            np.interp(value, grid, np.tanh(grid)) for value, grid in zip(affine, grids)
        ])
    target = (net.weights[-1] @ expected + net.biases[-1]).item()
    model.obj = pyo.Objective(expr=model.nn.y[0])
    for sense in (pyo.minimize, pyo.maximize):
        model.obj.sense = sense
        result = solver.solve(model, options={"TimeLimit": 3000, "Threads": 2})
        assert pyo.check_optimal_termination(result)
        assert pyo.value(model.obj) == pytest.approx(target, abs=1e-5)

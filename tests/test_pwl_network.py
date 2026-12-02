from pathlib import Path

import numpy as np
import pyomo.environ as pyo
import pytest

from hybopt.bounds import interval_bounds
from hybopt.embed import embed
from hybopt.net import FeedForwardNet


@pytest.mark.parametrize("segments", [4, 8, 16])
@pytest.mark.parametrize(
    "solver_name,encoding", [("appsi_highs", "DCC"), ("gurobi", "SOS2"), ("gurobi", "DCC")]
)
@pytest.mark.parametrize("point", [(0.37, -1.21), (-1.4, 0.82)])
def test_saved_tanh_network_at_fixed_input(segments, encoding, solver_name, point):
    solver = pyo.SolverFactory(solver_name)
    if not solver.available(exception_flag=False):
        pytest.skip(f"{solver_name} unavailable")
    folder = Path(__file__).resolve().parents[1] / "outputs/tanh/models/peaks__tanh__h2x10__t0"
    net = FeedForwardNet.load(folder)
    point = np.asarray(point)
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
        expected = np.array(
            [np.interp(value, grid, np.tanh(grid)) for value, grid in zip(affine, grids)]
        )
    target = (net.weights[-1] @ expected + net.biases[-1]).item()
    model.obj = pyo.Objective(expr=model.nn.y[0])
    for sense in (pyo.minimize, pyo.maximize):
        model.obj.sense = sense
        options = (
            {"TimeLimit": 3000, "Threads": 2} if solver_name == "gurobi" else {"time_limit": 3000}
        )
        result = solver.solve(model, options=options)
        assert pyo.check_optimal_termination(result)
        assert pyo.value(model.obj) == pytest.approx(target, abs=1e-5)


def test_constant_neuron_and_invalid_encoding():
    net = FeedForwardNet([[[0.0]], [[1.0]]], [[0.4], [0.0]], "tanh", [-1], [1])
    with pytest.raises(ValueError, match="representation"):
        embed(net, "tanh.pwl", representation="missing")
    block = embed(net, "tanh.pwl")
    assert block.x[1, 0].fixed
    assert pyo.value(block.x[1, 0]) == pytest.approx(np.tanh(0.4))

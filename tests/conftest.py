"""Tests marked ``gurobi`` are skipped when Pyomo cannot reach Gurobi (no ``hybopt[gurobi]``)."""

import pyomo.environ as pyo
import pytest

HAS_GUROBI = pyo.SolverFactory("gurobi_direct").available(exception_flag=False)


def pytest_collection_modifyitems(items):
    if HAS_GUROBI:
        return
    skip = pytest.mark.skip(reason="gurobi_direct is not available; install hybopt[gurobi]")
    for item in items:
        if item.get_closest_marker("gurobi") is not None:
            item.add_marker(skip)

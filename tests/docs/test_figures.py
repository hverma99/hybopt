"""The scripts in docs/figures, which the docs build runs to draw figures from the package code."""

import runpy
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

FIGURES = sorted((Path(__file__).resolve().parents[2] / "docs" / "figures").glob("*.py"))


@pytest.mark.parametrize("script", FIGURES, ids=lambda path: path.name)
def test_figure_script_runs(script):
    mpl.use("Agg")  # draw off screen
    runpy.run_path(str(script))
    plt.close("all")

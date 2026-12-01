"""The examples shown in the docs (docs/examples) and the README give the results they state."""

import re
import runpy
from pathlib import Path

import pyomo.environ as pyo
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 1e-6


def run_example(name: str) -> dict:
    """Run a script in docs/examples and return its global variables."""
    return runpy.run_path(str(ROOT / "docs" / "examples" / name))


def test_quickstart():
    example = run_example("quickstart.py")
    assert example["solution"].objective == pytest.approx(-1.0, abs=TOLERANCE)
    assert example["solution"].x == pytest.approx([1.0], abs=TOLERANCE)


def test_embed_in_model():
    example = run_example("embed_in_model.py")
    assert pyo.value(example["m"].objective) == pytest.approx(-0.1, abs=TOLERANCE)
    assert example["x"] == pytest.approx([1.0, 1.0], abs=TOLERANCE)


@pytest.mark.slow
def test_surrogate_to_optimum():
    # the optimum is exact for the surrogate; how close it lands to peaks depends on the training
    example = run_example("surrogate_to_optimum.py")
    net, solution = example["net"], example["solution"]
    assert solution.objective == pytest.approx(net.predict(solution.x)[0, 0], abs=1e-5)


def test_readme_code_runs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    assert blocks, "README.md has no python code block"
    for block in blocks:
        # running the README's own code is what this test is for
        exec(compile(block, "README.md", "exec"), {})  # noqa: S102

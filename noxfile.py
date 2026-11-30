"""
Nox sessions for hybopt: `nox` runs the tests on every supported Python; `nox -l` lists all sessions.
"""

import glob
import shutil

import nox

nox.needs_version = ">=2025.2.9"
nox.options.default_venv_backend = "uv|virtualenv"
nox.options.sessions = ["lint", "tests"]

PROJECT = nox.project.load_toml("pyproject.toml")
PYTHONS = nox.project.python_versions(PROJECT)
TORCH_CPU = "https://download.pytorch.org/whl/cpu"

# Imports every module of the installed wheel, so a file missing from the wheel fails the session.
IMPORT_ALL_MODULES = """
import importlib, pkgutil
import hybopt
for module in pkgutil.walk_packages(hybopt.__path__, "hybopt."):
    importlib.import_module(module.name)
print("hybopt", hybopt.__version__, "from", hybopt.__file__)
"""


def install_with_cpu_torch(session: nox.Session, *args: str) -> None:
    """Install torch from the CPU index first, so the CUDA build is never downloaded, then `args`."""
    session.install("torch", "--index-url", TORCH_CPU)
    session.install(*args)


@nox.session
def lint(session: nox.Session) -> None:
    """Run every prek hook on all files (developers usually run `prek -a` directly)."""
    session.install("prek")
    session.run("prek", "run", "--all-files", "--show-diff-on-failure", *session.posargs)


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """
    Run the tests with coverage checks.

    The total coverage must reach fail_under, and diff-cover requires every line changed against
    origin/main to be covered. Arguments go to pytest and skip both checks, e.g.
    `nox -s tests-3.14 -- -k registry`.
    """
    install_with_cpu_torch(
        session, "-e", ".[gurobi]", *nox.project.dependency_groups(PROJECT, "test")
    )
    if session.posargs:
        session.run("pytest", *session.posargs)
        return
    session.run("pytest", "--cov", "--cov-report=term-missing", "--cov-report=xml")
    session.run(
        "diff-cover",
        "coverage.xml",
        "--compare-branch=origin/main",
        "--branch-coverage",
        "--fail-under=100",
    )


@nox.session(reuse_venv=True)
def docs(session: nox.Session) -> None:
    """
    Build the HTML docs into docs/_build/html, with warnings as errors.
    `nox -s docs -- serve` also serves them at http://localhost:8000.
    """
    install_with_cpu_torch(session, "-e", ".", *nox.project.dependency_groups(PROJECT, "docs"))
    session.run("sphinx-build", "-M", "html", "docs", "docs/_build", "-W", "--keep-going")
    if "serve" in session.posargs:
        session.run("python", "-m", "http.server", "8000", "-d", "docs/_build/html")


@nox.session
def build(session: nox.Session) -> None:
    """Build the sdist and wheel into dist/, check them with twine, and import the installed wheel."""
    shutil.rmtree("dist", ignore_errors=True)
    session.install("build[uv]", "twine")
    session.run("python", "-m", "build", "--installer=uv")
    session.run("twine", "check", "--strict", *glob.glob("dist/*"))
    install_with_cpu_torch(session, *glob.glob("dist/*.whl"))
    session.chdir(session.create_tmp())
    session.run("python", "-c", IMPORT_ALL_MODULES)

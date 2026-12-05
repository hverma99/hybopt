#!/bin/bash
# Runtime study of the tanh methods on Princeton's Adroit cluster: one array task per benchmark, so
# each task writes only results/<benchmark>/tanh/ and the solves within a task run one at a time, as
# in the ReLU study. Submit from the project root after `uv sync --extra gurobi`:
#
#     sbatch scripts/slurm/benchmark_tanh.sbatch
#
# Rerunning resumes: scripts/benchmark.py skips the runs already in the CSVs.
#SBATCH --job-name=hybopt-tanh
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --constraint=skylake
#SBATCH --output=results/slurm-%A_%a.log

set -euo pipefail
BENCHMARKS=(peaks ackley himmelblau)
benchmark=${BENCHMARKS[$SLURM_ARRAY_TASK_ID]}

# The cluster's Gurobi license (what `module load gurobi/13.0.0` sets); gurobipy comes from the venv.
export GRB_LICENSE_FILE=/usr/licensed/gurobi/license/gurobi.lic

networks=$(cd outputs/tanh/models && ls -d "${benchmark}"__tanh__*)
.venv/bin/python scripts/benchmark.py configs/benchmark_tanh.yaml --networks $networks

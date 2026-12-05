#!/bin/bash
# Runtime study of the tanh methods on Princeton's Adroit cluster: one array task per network (60).
# Each task writes its own results-parts/<network>/<benchmark>/tanh/ folder, so no two tasks touch the
# same CSV; merge them into results/ afterwards (one CSV per benchmark and method, rows sorted as
# scripts/benchmark.py sorts them). Submit from the project root after `uv sync --extra gurobi`:
#
#     mkdir -p results-parts && sbatch scripts/slurm/benchmark_tanh.sbatch
#
# Resubmitting resumes: scripts/benchmark.py skips the runs already in a task's CSV.
#SBATCH --job-name=hybopt-tanh
#SBATCH --array=0-59
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --constraint=skylake
#SBATCH --output=results-parts/slurm-%A_%a.log

set -euo pipefail

# The cluster's Gurobi license (what `module load gurobi/13.0.0` sets); gurobipy comes from the venv.
export GRB_LICENSE_FILE=/usr/licensed/gurobi/license/gurobi.lic

networks=($(cd outputs/tanh/models && ls -d *__tanh__*/ | tr -d /))
network=${networks[$SLURM_ARRAY_TASK_ID]}
.venv/bin/python scripts/benchmark.py configs/benchmark_tanh.yaml \
    --output "results-parts/$network" --networks "$network"

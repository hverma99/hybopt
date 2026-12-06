#!/bin/bash
# Runtime study of the tanh methods on Princeton's Adroit cluster: one array task per network.
# Each task writes its own results-parts/<config name>/<network>/<benchmark>/tanh/ folder, so no two
# tasks touch the same CSV; merge them afterwards (one CSV per benchmark and method, rows sorted as
# scripts/benchmark.py sorts them). Submit from the project root after `uv sync --extra gurobi`:
#
#     mkdir -p results-parts && sbatch scripts/slurm/benchmark_tanh.sbatch
#
# runs configs/benchmark_tanh.yaml on all 60 tanh networks (array 0-59). Optional arguments: a config
# and a file with one network name per line (array task i runs line i + 1), e.g. the 10 h reruns
# of the networks that hit the 3000 s time limit:
#
#     sbatch --array=0-27 --time=11:00:00 --mem=32G scripts/slurm/benchmark_tanh.sbatch \
#         configs/benchmark_tanh_10h.yaml configs/benchmark_tanh_10h_networks.txt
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
config=${1:-configs/benchmark_tanh.yaml}
network_list=${2:-}

# The cluster's Gurobi license (what `module load gurobi/13.0.0` sets); gurobipy comes from the venv.
export GRB_LICENSE_FILE=/usr/licensed/gurobi/license/gurobi.lic

if [[ -n $network_list ]]; then
    mapfile -t networks < "$network_list"
else
    networks=($(cd outputs/tanh/models && ls -d *__tanh__*/ | tr -d /))
fi
network=${networks[$SLURM_ARRAY_TASK_ID]}
.venv/bin/python scripts/benchmark.py "$config" \
    --output "results-parts/$(basename "$config" .yaml)/$network" --networks "$network"

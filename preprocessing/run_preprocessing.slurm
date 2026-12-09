#!/bin/bash
#SBATCH --job-name=drift_preprocessing
#SBATCH --output=preprocessing/logs/preprocessing_%j.out
#SBATCH --error=preprocessing/logs/preprocessing_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=04:00:00

# Build the preprocessed tables and fault placement records of both datasets into results/preprocessing.
REPO=${SLURM_SUBMIT_DIR:-$PWD}
DATASETS=${DATASETS:-"cpu-partition m100"}
cd ${REPO} && source .venv/bin/activate || exit 1
# Bytecode goes to the node's local disk so the parallel workers do not flood the shared file server.
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID} DRIFT_THREADS=48 DRIFT_MEMORY=250GB PYTHONUNBUFFERED=1
set -o pipefail

# CPU partition tables from the raw pull, then its placement records.
cpu_partition() {
    python -m preprocessing.cpu_partition.run_preprocess && python -m preprocessing.injection.cpu_records --workers 16
}

# M100 channel contract, the tables of its 8 rack groups, then the placement records of every group.
m100() {
    python -m preprocessing.m100.build --stage contract || return 1
    seq 0 7 | xargs -P 8 -I{} python -m preprocessing.m100.build --stage group --group {} || return 1
    python -m preprocessing.injection.m100_records --stage development || return 1
    seq 0 7 | xargs -P 8 -I{} python -m preprocessing.injection.m100_records --stage test --group {}
}

echo "=== preprocessing [${DATASETS}] on $(hostname): $(date) ==="
PIDS=()
for dataset in ${DATASETS}; do
    case ${dataset} in
        cpu-partition) cpu_partition 2>&1 | sed -u 's/^/[cpu] /' & PIDS+=($!) ;;
        m100) m100 2>&1 | sed -u 's/^/[m100] /' & PIDS+=($!) ;;
        *) echo "unknown dataset ${dataset}"; exit 1 ;;
    esac
done
STATUS=0
for pid in "${PIDS[@]}"; do wait ${pid} || STATUS=1; done
echo "=== done (status ${STATUS}): $(date) ==="
exit ${STATUS}

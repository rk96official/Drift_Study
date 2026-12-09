#!/bin/bash
#SBATCH --job-name=drift_update_audit
#SBATCH --output=runs/logs/update_audit_%j.out
#SBATCH --error=runs/logs/update_audit_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --exclude=rpc-91-1

# Audit of every Local update under the 9 C ramps on the development rotations, seed 0, then the counts of absorbing and raising updates.
cd ${SLURM_SUBMIT_DIR:-.} || exit 1
mkdir -p runs/logs
source ${DRIFT_VENV:-.venv}/bin/activate || { echo "no venv, run bash setup_venv.sh first"; exit 1; }
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID:-$$}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
set -o pipefail
DETECTOR=${DETECTOR:?set DETECTOR=mlp_ae, gru or mlp_ae+gru}
SEED=${SEED:-0}
SMOKE_FLAG=$([ "${SMOKE:-0}" = 1 ] && echo --smoke)
STATUS=0
for DET in ${DETECTOR//+/ }; do
    echo "=== update audit ${DET} seed ${SEED} ${SMOKE_FLAG} on $(hostname): $(date) ==="
    python -m runs.update_audit --detector ${DET} --seed ${SEED} --parallel 16 --threads 8 ${SMOKE_FLAG} 2>&1 | { grep --line-buffered -v -i warning || true; }
    STATUS=$(( STATUS || $? ))
done
python -m evaluation.update_audit --detectors ${DETECTOR//+/,} --seed ${SEED} ${SMOKE_FLAG} || STATUS=1
echo "done with status ${STATUS}: $(date)"
exit ${STATUS}

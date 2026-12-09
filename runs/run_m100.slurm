#!/bin/bash
#SBATCH --job-name=drift_m100
#SBATCH --output=runs/logs/m100_%j.out
#SBATCH --error=runs/logs/m100_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=700G
#SBATCH --time=48:00:00
#SBATCH --exclude=rpc-91-1

# M100 replays by stage, see runs/m100.py.
cd ${SLURM_SUBMIT_DIR:-.} || exit 1
mkdir -p runs/logs
source ${DRIFT_VENV:-.venv}/bin/activate || { echo "no venv, run bash setup_venv.sh first"; exit 1; }
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID:-$$}
unset DRIFT_RESULTS DRIFT_DEVICE
set -o pipefail
PARALLEL=${PARALLEL:-32}
THREADS=${THREADS:-4}
export OMP_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS} TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
STAGES=${STAGES:?set STAGES}
DETECTOR=${DETECTOR:?set DETECTOR=mlp_ae or gru}
SEED=${SEED:-0}
GROUPS_LIST=${GROUPS_LIST:-0+1+2+3+4+5+6+7}
STATUS=0
for DET in ${DETECTOR//+/ }; do
    for S in ${SEED//+/ }; do
        for STAGE in ${STAGES//+/ }; do
            echo "=== ${STAGE} ${DET} seed ${S} on $(hostname) as ${PARALLEL} x ${THREADS}: $(date) ==="
            python -m runs.m100 --stage ${STAGE} --detector ${DET} --seed ${S} --groups ${GROUPS_LIST//+/,} --parallel ${PARALLEL} --threads ${THREADS} 2>&1 | { grep --line-buffered -v -i warning || true; }
            [ $? -eq 0 ] || { STATUS=1; echo "${STAGE} failed, later stages skipped"; break 3; }
        done
    done
done
echo "done with status ${STATUS}: $(date)"
exit ${STATUS}

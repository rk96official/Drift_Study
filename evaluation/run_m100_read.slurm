#!/bin/bash
#SBATCH --job-name=drift_read_m100
#SBATCH --output=evaluation/logs/m100_read_%j.out
#SBATCH --error=evaluation/logs/m100_read_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --exclude=rpc-91-1

# M100 reads of both detectors.
cd ${SLURM_SUBMIT_DIR:-.} || exit 1
mkdir -p evaluation/logs
source ${DRIFT_VENV:-.venv}/bin/activate || { echo "no venv, run bash setup_venv.sh first"; exit 1; }
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID:-$$}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
READ=${READ:-rows}
[ "${READ}" = "all" ] && READ="rows labels tuned tuned_test events endpoints retention"
SEED=${SEED:-0}
DETECTORS=${DETECTORS:-mlp_ae gru}
WORKERS=${WORKERS:-22}
STATUS=0
for R in ${READ}; do
    echo "=== ${R}: $(date) ==="
    if [ "${R}" = screen ]; then
        python -m evaluation.m100_screen --workers 44 || { STATUS=1; break; }
        continue
    fi
    if [ "${R}" = temperature_changes ]; then
        python -W ignore -m evaluation.m100_temperature_changes --workers 32 || { STATUS=1; break; }
        continue
    fi
    case ${R} in
        labels) COMMAND="evaluation.m100_tuned --step labels" ;;
        tuned) COMMAND="evaluation.m100_tuned --step development" ;;
        tuned_test) COMMAND="evaluation.m100_tuned --step test" ;;
        *) COMMAND="evaluation.m100_${R}" ;;
    esac
    for DET in ${DETECTORS}; do
        python -m ${COMMAND} --detector ${DET} --seed ${SEED} --workers ${WORKERS} > evaluation/logs/m100_${R}_${DET}_${SLURM_JOB_ID}.log 2>&1 &
    done
    for DET in ${DETECTORS}; do wait -n || STATUS=1; done
    for DET in ${DETECTORS}; do tail -n 20 evaluation/logs/m100_${R}_${DET}_${SLURM_JOB_ID}.log; done
    [ ${STATUS} -ne 0 ] && { echo "=== ${R} failed, later reads skipped ==="; break; }
done
echo "=== done (status ${STATUS}): $(date) ==="
exit ${STATUS}

#!/bin/bash
#SBATCH --job-name=drift_cpu
#SBATCH --output=runs/logs/cpu_%j.out
#SBATCH --error=runs/logs/cpu_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=rpc-91-[1-6]

# CPU partition replays.
cd ${SLURM_SUBMIT_DIR:-.} || exit 1
mkdir -p runs/logs
source ${DRIFT_VENV:-.venv}/bin/activate || { echo "no venv, run bash setup_venv.sh first"; exit 1; }
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID:-$$}
export TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
unset DRIFT_RESULTS DRIFT_DEVICE
set -o pipefail
PART=${PART:?set PART}
DETECTOR=${DETECTOR:?set DETECTOR=mlp_ae or gru}
SEED=${SEED:-0}
PERIOD=${PERIOD:-development}
[[ "+${PART}+" =~ \+(selective|tuning|tuned)\+ ]] && { bash setup_external.sh || exit 1; }
# Run one module with parallel processes times threads, dropping warning lines from the log.
step() {
    local parallel=$1 threads=$2; shift 2
    echo "=== $* on $(hostname): $(date) ==="
    OMP_NUM_THREADS=${threads} MKL_NUM_THREADS=${threads} python -m "$@" --parallel ${parallel} --threads ${threads} 2>&1 | { grep --line-buffered -v -i warning || true; }
}
STATUS=0
for DET in ${DETECTOR//+/ }; do
    for S in ${SEED//+/ }; do
        FIRST=1
        for P in ${PERIOD//+/ }; do
            # Parts with their own period plan run once.
            for PT in ${PART//+/ }; do
                ARGS="--detector ${DET} --seed ${S}"
                case ${PT} in
                    # Seeds 1-4 ran with 16 threads per case, and the thread count moves the float noise of the linear adapters.
                    period) step 8 $([ ${S} = 0 ] && echo 8 || echo 16) runs.cpu_partition ${ARGS} --period ${P} ;;
                    exposure|screened|heat|physical) step 16 8 runs.cpu_partition_extras --part ${PT} ${ARGS} --period ${P} ;;
                    heat_confirm) [ ${FIRST} = 0 ] || step 16 8 runs.cpu_partition_extras --part ${PT} ${ARGS} ;;
                    tuned_heat|monthly_heat|triggered) [ ${FIRST} = 0 ] || step 32 4 runs.cpu_partition_methods --part ${PT} ${ARGS} ;;
                    selective|monthly|tuning|tuned) step 32 4 runs.cpu_partition_methods --part ${PT} ${ARGS} --period ${P} ${ONLY:+--only ${ONLY//+/,}} ;;
                    learning_rate) step 16 8 runs.cpu_partition_sensitivity --part learning_rate ${ARGS} --period ${P} ;;
                    # Test seeds 1 to 4 replay with 8 threads per case and fit their levels with 16.
                    test_seeds) [ ${FIRST} = 0 ] || { step 16 8 runs.cpu_partition_sensitivity --part test_seeds ${ARGS} --stages replay &&
                        step 8 16 runs.cpu_partition_sensitivity --part test_seeds ${ARGS} --stages levels; } ;;
                    onset) step 16 8 runs.cpu_partition_onset ${ARGS} --period ${P} ${STAGES:+--stages ${STAGES//+/,}} ${ARMS:+--arms ${ARMS//+/,}} ;;
                    *) echo "unknown part ${PT}"; false ;;
                esac
                [ $? -eq 0 ] || STATUS=1
            done
            FIRST=0
        done
    done
done
echo "done with status ${STATUS}: $(date)"
exit ${STATUS}

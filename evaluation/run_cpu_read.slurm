#!/bin/bash
#SBATCH --job-name=drift_read_cpu
#SBATCH --output=evaluation/logs/cpu_read_%j.out
#SBATCH --error=evaluation/logs/cpu_read_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --exclude=rpc-91-1

# Reads of the CPU partition replays.
cd ${SLURM_SUBMIT_DIR:-.} || exit 1
mkdir -p evaluation/logs
source ${DRIFT_VENV:-.venv}/bin/activate || { echo "no venv, run bash setup_venv.sh first"; exit 1; }
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID:-$$}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
READ=${READ:?set READ}
DETECTORS=${DETECTORS:-mlp_ae gru}
LOG=evaluation/logs/${SLURM_JOB_ID:-$$}
STATUS=0
SEED=${SEED:-0}
PERIOD=${PERIOD:-development}
# Detector-free reads and their commands.
declare -A ONCE=([screen]="sensor_screen --workers 48" [physics]="physics_screen --step fit --workers 24"
                 [physics_flags]="physics_screen --step flags --workers 24" [dose]="thermal_dose" [frozen_burden]="frozen_burden --workers 48"
                 [learning_rate]="cpu_sensitivity --part learning_rate --workers 24" [seeds]="cpu_sensitivity --part seeds --workers 24"
                 [after_detection]="cpu_thermal_checks --part after_detection --workers 16"
                 [achieved_rates]="cpu_thermal_checks --part achieved_rates --workers 16")
for S in ${SEED//+/ }; do
    for P in ${PERIOD//+/ }; do
        for R in ${READ//+/ }; do
            echo "=== ${R}, ${P}, seed ${S}: $(date) ==="
            if [ -n "${ONCE[${R}]}" ]; then python -m evaluation.${ONCE[${R}]} || STATUS=1; continue; fi
            MODULE=evaluation.cpu_${R} EXTRA=""
            [ ${R} = onset_masked ] && MODULE=evaluation.cpu_onset EXTRA="--masked"
            [ ${R} = retention ] && EXTRA="--injects ${INJECTS:?set INJECTS} $([ -n "${SCREENED}" ] && echo --screened) $([ -n "${EXTRAS}" ] && echo --extras) $([ -n "${SUBDIR}" ] && echo --subdir ${SUBDIR})"
            [[ " selective retention " == *" ${R} "* ]] && [ -n "${METHODS}" ] && EXTRA="${EXTRA} --methods ${METHODS}"
            for DET in ${DETECTORS}; do
                python -m ${MODULE} --detector ${DET} --seed ${S} --period ${P} --workers 24 ${EXTRA} > ${LOG}_${R}_${DET}_s${S}_${P}.log 2>&1 &
            done
            for DET in ${DETECTORS}; do wait -n || STATUS=1; done
            for DET in ${DETECTORS}; do tail -n 20 ${LOG}_${R}_${DET}_s${S}_${P}.log; done
        done
    done
done
echo "done with status ${STATUS}: $(date)"
exit ${STATUS}

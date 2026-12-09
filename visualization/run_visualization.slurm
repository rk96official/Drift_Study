#!/bin/bash
#SBATCH --job-name=drift_figures
#SBATCH --output=visualization/logs/figures_%j.out
#SBATCH --error=visualization/logs/figures_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=rpc-91-1

cd ${SLURM_SUBMIT_DIR:-.} || exit 1
mkdir -p visualization/logs
source ${DRIFT_VENV:-.venv}/bin/activate || { echo "no venv, run bash setup_venv.sh first"; exit 1; }
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID:-$$}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export DRIFT_FONT_DIRS=${DRIFT_FONT_DIRS:-../INSIGHT-HPC/assets/fonts}
STEPS=${STEPS:-data+figures}
FIGURES=${FIGURES:-all}
STATUS=0
if [[ ${STEPS} == *data* ]]; then
    python -m visualization.fig1_motivation --workers 16 || STATUS=1
    python -m visualization.fig5_family_matrix || STATUS=1
fi
if [[ ${STEPS} == *figures* ]]; then
    python -m visualization.make_figures $([ ${FIGURES} = all ] || echo --figures ${FIGURES//+/,}) || STATUS=1
fi
echo "done with status ${STATUS}: $(date)"
exit ${STATUS}

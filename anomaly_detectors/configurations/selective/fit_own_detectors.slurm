#!/bin/bash
#SBATCH --job-name=drift_own_detectors
#SBATCH --output=/mnt/DISCL/home/rukadel/Drift_Anomaly_Study/anomaly_detectors/logs/own_detectors_%j.out
#SBATCH --error=/mnt/DISCL/home/rukadel/Drift_Anomaly_Study/anomaly_detectors/logs/own_detectors_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --exclude=rpc-91-1

# Fit the own detectors of Le et al. and MemStream on both datasets, 4 at a time with 16 threads each, into results/anomaly_detectors/<dataset>/{le,memstream}_s0.
# Fits are built in a per-job folder and replace the saved fits only when all succeeded. Needs the MLP-AE seed 0 models and bash setup_external.sh.
# FITS limits the run to a list of method:dataset pairs
#   sbatch --export=ALL,FITS=le:m100 anomaly_detectors/configurations/selective/fit_own_detectors.slurm
REPO=/mnt/DISCL/home/rukadel/Drift_Anomaly_Study
cd ${REPO} || exit 1
# Keep bytecode on the node's local disk so many workers do not flood the shared file server.
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID:-$$}
set -o pipefail
source ${DRIFT_VENV:-${REPO}/.venv}/bin/activate || { echo "=== no project venv: run bash setup_venv.sh first ==="; exit 1; }
bash setup_external.sh || exit 1
unset DRIFT_RESULTS
export DRIFT_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
OUT=${REPO}/results/anomaly_detectors
BUILD=${REPO}/results/.build_own_detectors_${SLURM_JOB_ID:-$$}
LOGS=${REPO}/anomaly_detectors/logs/own_${SLURM_JOB_ID:-$$}
mkdir -p ${LOGS}
echo "=== own detectors on $(hostname), $(nproc) cpus: $(date) ==="

# Fit one method and dataset into the build folder, with the full log in LOGS and one result line here.
fit_one() {
    log=${LOGS}/$1_$2.log
    if python -m anomaly_detectors.configurations.selective.fit_own_detectors --method $1 --dataset $2 --out ${BUILD}/$2/$1_s0 > ${log} 2>&1; then
        echo "[$1 $2] $(tail -1 ${log}) ($(date +%H:%M))"
    else
        echo "[$1 $2] FAILED, see ${log}:"; tail -5 ${log}; return 1
    fi
}
export -f fit_one
export BUILD LOGS

rm -rf ${BUILD}
FITS=${FITS:-memstream:cpu-partition memstream:m100 le:cpu-partition le:m100}
echo ${FITS} | tr ' ' '\n' | tr ':' ' ' | xargs -P 4 -L 1 bash -c 'fit_one $0 $1'
if [ $? -ne 0 ]; then
    echo "=== a fit failed: $(date); ${OUT} left unchanged ==="
    rm -rf ${BUILD}
    exit 1
fi
for model in ${BUILD}/*/*; do
    target=${OUT}/$(basename $(dirname ${model}))/$(basename ${model})
    mkdir -p $(dirname ${target}) && rm -rf ${target} && mv ${model} ${target} && echo "=== replaced ${target} ==="
done
rm -rf ${BUILD}
echo "=== done: $(date) ==="

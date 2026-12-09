#!/bin/bash
#SBATCH --job-name=drift_detectors
#SBATCH --output=anomaly_detectors/logs/detectors_%j.out
#SBATCH --error=anomaly_detectors/logs/detectors_%j.err
#SBATCH --partition=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400G
#SBATCH --time=06:00:00

# Train the MLP-AE and GRU on both datasets and five seeds into results/anomaly_detectors, then write the per-row MLP-AE thresholds M2N2 needs.
# Command to run sbatch --export=ALL,DETECTORS=gru,DATASETS=m100,SEEDS="0 1" anomaly_detectors/run_detectors.slurm
REPO=${SLURM_SUBMIT_DIR:-$PWD}
DETECTORS=${DETECTORS:-"mlp_ae gru"}
DATASETS=${DATASETS:-"cpu-partition m100"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
LOGS=${REPO}/anomaly_detectors/logs/train_${SLURM_JOB_ID}
cd ${REPO} && source .venv/bin/activate || exit 1
mkdir -p ${LOGS}
# Bytecode goes to the node's local disk so the parallel workers do not flood the shared file server.
export PYTHONPYCACHEPREFIX=/tmp/drift_pycache_${SLURM_JOB_ID} OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 DRIFT_THREADS=32 PYTHONUNBUFFERED=1 LOGS

# Four trainings at a time, each with its own log.
for detector in ${DETECTORS}; do for dataset in ${DATASETS}; do for seed in ${SEEDS}; do echo ${detector} ${dataset} ${seed}; done; done; done |
    xargs -P 4 -L 1 sh -c 'python -m anomaly_detectors.train --detector $0 --dataset $1 --seed $2 > ${LOGS}/$0_$1_s$2.log 2>&1 && echo "$0 $1 s$2 trained" || echo "$0 $1 s$2 FAILED, see ${LOGS}/$0_$1_s$2.log"'

# M2N2 compares per-row errors, so every MLP-AE also gets per-row validation thresholds.
if [[ " ${DETECTORS} " == *" mlp_ae "* ]]; then
    for dataset in ${DATASETS}; do for seed in ${SEEDS}; do
        DRIFT_THREADS=12 python -m anomaly_detectors.configurations.selective.m2n2 --dataset ${dataset} --seed ${seed} &
    done; done
    wait
fi
echo "=== done: $(date) ==="

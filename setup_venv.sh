#!/bin/bash
# Builds .venv with Python 3.11 and the pinned packages of requirements.txt, and the job log folders. DRIFT_PYTHON picks the interpreter and DRIFT_VENV the folder.
set -e
REPO=$(cd "$(dirname "$0")" && pwd)
VENV=${DRIFT_VENV:-${REPO}/.venv}
"${DRIFT_PYTHON:-python3.11}" -m venv "${VENV}"
"${VENV}/bin/python" -m pip install --quiet --upgrade pip
"${VENV}/bin/python" -m pip install --quiet -r "${REPO}/requirements.txt"
# SLURM opens each job's log before the job starts, so the log folders must exist first.
mkdir -p "${REPO}"/{preprocessing,anomaly_detectors,runs,evaluation,visualization,extras}/logs
echo "ready, run source ${VENV}/bin/activate"

#!/bin/bash
# Fetches the code of Le et al. that the Le et al. configuration imports into external/, at a pinned commit.
set -e
REPO=$(cd "$(dirname "$0")" && pwd)
URL=${DRIFT_LE_URL:-https://github.com/rk96official/Drift-Aware_AD.git}
COMMIT=f13b7699bfb9bd86f44a37c2d42882476128ae52
DEST=${REPO}/external/Drift-Aware_AD
if [ ! -d "${DEST}/.git" ]; then
    mkdir -p "${REPO}/external"
    git clone --quiet "${URL}" "${DEST}"
    git -C "${DEST}" checkout --quiet "${COMMIT}"
fi
HAVE=$(git -C "${DEST}" rev-parse HEAD)
[ "${HAVE}" = "${COMMIT}" ] || { echo "${DEST} is at ${HAVE}, not the pinned ${COMMIT}"; exit 1; }
echo "Le et al. code ready at ${DEST}"

#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${DATASET_ROOT:-}" ]; then
    if [ -d "$HOME/Datasets" ]; then
        DATASET_ROOT="$HOME/Datasets"
    else
        DATASET_ROOT="$(dirname "$SCRIPT_DIR")/Datasets"
    fi
fi

SEQ_NAME="${1:-rgbd_dataset_freiburg3_walking_halfsphere}"
ASSOC_FILE="${2:-Examples/RGB-D/fr3_walking_hs.txt}"

cd "$SCRIPT_DIR"
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM3.yaml "${DATASET_ROOT}/${SEQ_NAME}" "${ASSOC_FILE}"

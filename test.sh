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

SEQ_NAME="${1:-rgbd_dataset_freiburg3_walking_xyz}"

cd "${DATASET_ROOT}/${SEQ_NAME}/Results"
evo_ape tum ../groundtruth.txt KeyFrameTrajectory.txt -v -a --plot
evo_rpe tum ../groundtruth.txt CameraTrajectory.txt -va --delta 0.5 --delta_unit m --plot
evo_rpe tum ../groundtruth.txt CameraTrajectory.txt -va --pose_relation angle_deg --delta 0.5 --delta_unit m --plot

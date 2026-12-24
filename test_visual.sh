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

cd "${DATASET_ROOT}/${SEQ_NAME}/Results"

echo "=========================================="
echo "生成轨迹评估可视化 (仅生成论文指定图片)"
echo "=========================================="

python3 "${SCRIPT_DIR}/evaluation/evaluate_ate_scale.py" \
    ../groundtruth.txt \
    CameraTrajectory.txt \
    --plot "${SCRIPT_DIR}/evo_traj_camera_vs_gt_xy_final_white.png" \
    --plot_error "${SCRIPT_DIR}/rpe_camera_vs_gt_blue_white_bg.png" \
    --verbose

echo ""
echo "=========================================="
echo "可视化完成！已在根目录下生成："
echo "  - rpe_camera_vs_gt_blue_white_bg.png"
echo "  - evo_traj_camera_vs_gt_xy_final_white.png"
echo "=========================================="

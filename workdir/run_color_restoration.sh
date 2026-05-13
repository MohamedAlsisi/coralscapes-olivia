#!/bin/bash
#SBATCH --job-name=color_restore
#SBATCH --account=nn10058k
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --output=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/logs/color_restore_%j.log

PYTHON_EXEC=/cluster/projects/nn10058k/alsisi/envs/sam/bin/python
WORK_DIR=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts

cd $WORK_DIR

echo "Starting Underwater Color Restoration Experiment..."

$PYTHON_EXEC scripts/color_restoration_experiment.py \
    --data-root /cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes \
    --checkpoint /cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/checkpoints/model_checkpoints/dpt-dinov2-giant_lora_run/model_best \
    --output-dir /cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/experiments/color_restoration \
    --n-images 20

echo "Done!"

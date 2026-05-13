#!/bin/bash
#SBATCH --job-name=dpt_giant_v4_epfl
#SBATCH --account=nn10058k
#SBATCH --qos=nn10058k
#SBATCH --partition=accel
#SBATCH --gres=gpu:h200:1
#SBATCH --time=48:00:00
#SBATCH --mem=64G
#SBATCH --output=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/logs/train_dpt_giant_v4_epfl_%j.log

# Execute with absolute python path (ARM compatible environment)
PYTHON_EXEC=/cluster/projects/nn10058k/alsisi/envs/sam_arm/bin/python3.11

# WandB Authentication
export WANDB_API_KEY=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

# Redirect W&B local files to project storage to avoid filling up home directory quota
export WANDB_DIR=/cluster/projects/nn10058k/alsisi/wandb
export WANDB_CACHE_DIR=/cluster/projects/nn10058k/alsisi/wandb/cache
mkdir -p $WANDB_DIR $WANDB_CACHE_DIR

WORK_DIR=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts
CKPT_DIR=$WORK_DIR/checkpoints/model_checkpoints/dpt-dinov2-giant_lora_v4_epfl_run
CONFIG=$WORK_DIR/configs/dpt-dinov2-giant_lora_v4_epfl_exact.yaml

cd $WORK_DIR/benchmark_runs

# Find latest epoch checkpoint to resume from
LATEST_CKPT=$(ls -t $CKPT_DIR/model_epoch* 2>/dev/null | head -1)

if [ -n "$LATEST_CKPT" ]; then
    echo "Resuming from checkpoint: $LATEST_CKPT"
    $PYTHON_EXEC train.py --config $CONFIG --resume-from "$LATEST_CKPT"
else
    echo "Starting fresh training (no checkpoint found)"
    $PYTHON_EXEC train.py --config $CONFIG
fi

echo "Training job finished!"

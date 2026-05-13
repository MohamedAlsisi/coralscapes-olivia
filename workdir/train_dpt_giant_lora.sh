#!/bin/bash
#SBATCH --job-name=dpt_giant_coralscapes
#SBATCH --account=nn10058k
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:2
#SBATCH --time=168:00:00
#SBATCH --mem=64G
#SBATCH --output=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/logs/train_dpt_giant_%j.log

# Execute with absolute python path
PYTHON_EXEC=/cluster/projects/nn10058k/alsisi/envs/sam/bin/python

# WandB Authentication
export WANDB_API_KEY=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
# export WANDB_MODE=offline

# Redirect W&B local files to project storage to avoid filling up home directory quota
export WANDB_DIR=/cluster/projects/nn10058k/alsisi/wandb
export WANDB_CACHE_DIR=/cluster/projects/nn10058k/alsisi/wandb/cache
mkdir -p $WANDB_DIR $WANDB_CACHE_DIR

cd /cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/benchmark_runs

echo "Starting training DPT DINOv2-Giant (LoRA)..."
$PYTHON_EXEC train.py --config ../configs/dpt-dinov2-giant_lora.yaml
echo "Training finished!"

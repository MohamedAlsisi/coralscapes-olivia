#!/bin/bash
#SBATCH --job-name=segformer_b5_coralscapes
#SBATCH --account=nn10058k
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=64G
#SBATCH --output=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/logs/train_segf_b5_%j.log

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

echo "Starting training Segformer MiT-b5 (Stronger Augmentations)..."
$PYTHON_EXEC train.py --config ../configs/segformer-mit-b5_stronger_aug.yaml
echo "Training finished!"

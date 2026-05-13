#!/bin/bash
# Script to build ARM-compatible environment on Olivia

ENV_PATH=/cluster/projects/nn10058k/alsisi/envs/sam_arm

echo "Creating virtual environment in $ENV_PATH..."
/usr/bin/python3.11 -m venv $ENV_PATH

source $ENV_PATH/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing core dependencies..."
# Use index for torch to get correct version if needed, but standard should work
pip install numpy pandas matplotlib jupyter glob2 scikit-image tqdm ipywidgets ipython seaborn

echo "Installing ML dependencies..."
pip install torch torchvision torchaudio datasets transformers albumentations wandb torchmetrics segmentation-models-pytorch peft

echo "Installing local package in editable mode..."
pip install -e /cluster/projects/nn10058k/alsisi/repos/coralscapesScripts

echo "Environment build complete!"

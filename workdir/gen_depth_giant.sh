#!/bin/bash
#SBATCH --job-name=depth_giant
#SBATCH --account=nn10058k
#SBATCH --qos=nn10058k
#SBATCH --partition=accel
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --output=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/logs/depth_giant_%j.log

# Use absolute python path from the project environment
PYTHON_EXEC=/cluster/projects/nn10058k/alsisi/envs/sam_arm/bin/python3.11

export PYTHONPATH=$PYTHONPATH:$(pwd)

# Correct Data Path found in /cluster/projects/nn10058k/alsisi/datasets/
DATA_PATH=/cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes/leftImg8bit

# Ensure output directory exists
mkdir -p depth_maps_giant

# Run the depth generation script
$PYTHON_EXEC scripts/generate_depth_maps.py \
    --input_dir $DATA_PATH \
    --output_dir depth_maps_giant/ \
    --model depth-anything/Depth-Anything-V2-Large-hf

echo "Depth map generation complete."

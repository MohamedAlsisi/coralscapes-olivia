#!/bin/bash
#SBATCH --job-name=uifm_simulation
#SBATCH --account=nn10058k
#SBATCH --qos=nn10058k
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --output=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/logs/uifm_simulation_%j.log

# Use absolute python path
PYTHON_EXEC=/cluster/projects/nn10058k/alsisi/envs/sam_arm/bin/python3.11

export PYTHONPATH=$PYTHONPATH:$(pwd)

# Run the simulation
# --num_aug 1: Generate one turbid version per image
# --water_type type_9: Use Jerlov 9C (most turbid)
$PYTHON_EXEC scripts/apply_uifm.py \
    --img_dir /cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes/leftImg8bit \
    --depth_dir depth_maps_giant \
    --output_dir water_columns \
    --num_aug 1 \
    --water_type type_9

echo "UIFM Simulation complete."

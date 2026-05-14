#!/bin/bash
#SBATCH --job-name=uwcnn_full_synthesis
#SBATCH --account=nn10058k
#SBATCH --qos=nn10058k
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --output=/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/logs/uwcnn_synthesis_%j.log

# Use absolute python path
PYTHON_EXEC=/cluster/projects/nn10058k/alsisi/envs/sam_arm/bin/python3.11

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "Starting Step 1: Scene Radiance Recovery (UDCP)..."
$PYTHON_EXEC scripts/recover_radiance.py \
    --input_dir /cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes/leftImg8bit \
    --output_dir gt_images

echo "Starting Step 4: Turbid Coastal Synthesis (Li et al. / UWCNN)..."
$PYTHON_EXEC scripts/synthesize_turbidity.py \
    --gt_dir gt_images \
    --depth_dir depth_maps_giant \
    --output_root dataset \
    --num_aug 1

echo "Starting Step 5: Verification..."
$PYTHON_EXEC scripts/verify_parity.py

echo "Full UWCNN Synthesis Pipeline Complete."

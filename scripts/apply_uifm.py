"""
Underwater Scene Prior Inspired Deep Underwater Image and Video Enhancement
Python implementation of Step 2: Physics-Based Degradation (Jerlov 9C)

Reference:
Li C, Anwar S, Porikli F. Underwater scene prior inspired deep underwater image and video enhancement[J]. 
Pattern Recognition, 2020, 98: 107038.
Contact: lichongyi25@gmail.com
"""

import os
import glob
import cv2
import numpy as np
from tqdm import tqdm
import argparse
import random

def apply_uifm(image_path, depth_path, output_root, water_type, num_aug=1):
    """
    Applies the Underwater Image Formation Model (UIFM) to simulate turbidity.
    """
    # Create subdirectories
    gt_dir = os.path.join(output_root, "gt")
    trans_dir = os.path.join(output_root, "transmission_map")
    uw_dir = os.path.join(output_root, "underwater_image")
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(trans_dir, exist_ok=True)
    os.makedirs(uw_dir, exist_ok=True)

    # Load image and depth
    image = cv2.imread(image_path)
    if image is None:
        return
    image = image.astype(np.float32) / 255.0
    
    # Load 16-bit depth
    depth_16bit = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_16bit is None:
        return
    
    # Normalize depth to [0, 1]
    # In Task 1, we saved 0.0 as close and 65535 as far
    depth0 = depth_16bit.astype(np.float32) / 65535.0

    img_name = os.path.splitext(os.path.basename(image_path))[0]

    for j in range(num_aug):
        # Randomized parameters for turbidity variety
        # deep: vertical depth (affects ambient light A)
        # horization: horizontal attenuation factor
        deep = 5.0 - 2.0 * random.random()
        horization = 15.0 - 14.5 * random.random()

        # Calculate Veiling Light (A) for each channel
        # TYPE order in MATLAB code is [B, G, R] or [R, G, B]?
        # Usually Jerlov values are given for specific wavelengths.
        # Based on type_9=[0.55, 0.46, 0.29], Red is often attenuated most in turbid water.
        # But MATLAB imread is BGR? No, imread is usually RGB in recent MATLAB, 
        # but let's stick to the indices: TYPE[0]=R, TYPE[1]=G, TYPE[2]=B.
        
        A = np.zeros_like(image)
        t = np.zeros_like(image)
        I = np.zeros_like(image)

        for c in range(3):
            # A_c = 1.5 * TYPE(c)^deep
            ac_val = 1.5 * (water_type[c] ** deep)
            # t_c = TYPE(c)^(depth * horization)
            # We use depth0 (0=close, 1=far)
            t_c = water_type[c] ** (depth0 * horization)
            
            # UIFM: I = A * J * t + (1 - t) * A
            # image is J (Ground Truth)
            I[:, :, c] = ac_val * image[:, :, c] * t_c + (1.0 - t_c) * ac_val

        # Clip and convert back to uint8
        I_uint8 = (np.clip(I, 0, 1) * 255.0).astype(np.uint8)
        gt_uint8 = (image * 255.0).astype(np.uint8)
        # Transmission map for visualization/debugging (0-255)
        trans_uint8 = (np.clip(t_c, 0, 1) * 255.0).astype(np.uint8)

        # Save files
        suffix = f"_deep_{deep:.2f}_hori_{horization:.2f}"
        cv2.imwrite(os.path.join(gt_dir, f"{img_name}{suffix}.png"), gt_uint8)
        cv2.imwrite(os.path.join(trans_dir, f"{img_name}{suffix}.png"), trans_uint8)
        cv2.imwrite(os.path.join(uw_dir, f"{img_name}{suffix}.png"), I_uint8)

def main():
    parser = argparse.ArgumentParser(description="Simulate Underwater Turbidity using Jerlov 9C")
    parser.add_argument("--img_dir", default="/cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes/leftImg8bit", help="Path to clean images")
    parser.add_argument("--depth_dir", default="depth_maps_giant", help="Path to 16-bit depth maps")
    parser.add_argument("--output_dir", default="water_columns", help="Path to save simulated images")
    parser.add_argument("--num_aug", type=int, default=1, help="Number of augmentations per image")
    parser.add_argument("--water_type", default="type_9", help="Jerlov water type (type_I, type_IA, ..., type_9)")
    
    args = parser.parse_args()

    # Jerlov Water Type Coefficients [R, G, B]
    # Note: These values are ratios of transmission per meter.
    water_types = {
        "type_I":   [0.85, 0.961, 0.982],
        "type_IA":  [0.84, 0.955, 0.975],
        "type_IB":  [0.83, 0.95, 0.968],
        "type_II":  [0.80, 0.925, 0.94],
        "type_III": [0.75, 0.885, 0.89],
        "type_1":   [0.75, 0.885, 0.875],
        "type_3":   [0.71, 0.82, 0.8],
        "type_5":   [0.67, 0.73, 0.67],
        "type_7":   [0.62, 0.61, 0.5],
        "type_9":   [0.55, 0.46, 0.29] # Jerlov 9C: brownish-yellow, most turbid
    }

    selected_type = water_types.get(args.water_type, water_types["type_9"])
    
    # Get clean images recursively
    img_exts = ['*.png', '*.jpg', '*.jpeg']
    clean_images = []
    for ext in img_exts:
        clean_images.extend(glob.glob(os.path.join(args.img_dir, "**", ext), recursive=True))

    print(f"Starting simulation using {args.water_type} coefficients: {selected_type}")
    print(f"Found {len(clean_images)} potential images to process.")

    processed_count = 0
    for img_path in tqdm(clean_images, desc="Simulating Turbidity"):
        # Match depth map filename (e.g. site1_001_leftImg8bit.png -> site1_001_leftImg8bit.png in depth_dir)
        img_name = os.path.basename(img_path)
        depth_path = os.path.join(args.depth_dir, os.path.splitext(img_name)[0] + ".png")
        
        if os.path.exists(depth_path):
            apply_uifm(img_path, depth_path, args.output_dir, selected_type, args.num_aug)
            processed_count += 1
    
    print(f"Successfully processed {processed_count} images.")

if __name__ == "__main__":
    main()

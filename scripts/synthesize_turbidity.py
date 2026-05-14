import os
import glob
import cv2
import numpy as np
from tqdm import tqdm
import argparse
import random
import json

def synthesize_underwater(J, d, water_type, scene_depth, visibility):
    """
    Core Li et al. (UWCNN) Synthesis Formula:
    A = 1.5 * (Type ^ scene_depth)
    t = Type ^ (d(x) * visibility)
    I = A * J * t + A * (1 - t)
    
    J: Ground truth radiance (float32, [0, 1])
    d: Depth map (float32, [0, 1])
    water_type: Attenuation vector (3,)
    """
    # J is BGR, water_type should be BGR to match
    # Note: MATLAB code used TYPE(1), TYPE(2), TYPE(3). 
    # If TYPE was RGB, then c=0 is R.
    # In OpenCV, c=2 is R.
    
    # Ambient Light A (Broadcasting across H, W)
    # A = 1.5 * (TYPE ^ scene_depth)
    A = 1.5 * (water_type ** scene_depth)
    
    # Transmission t (H, W, 3)
    t = np.zeros_like(J)
    for c in range(3):
        # t = Type ^ (d(x) * visibility)
        t[:, :, c] = water_type[c] ** (d * visibility)
        
    # Final Image I = A * J * t + A * (1 - t)
    # This matches exactly: A * J * t + A - A * t
    I = A * J * t + A * (1.0 - t)
    
    return np.clip(I, 0, 1), t

def main():
    parser = argparse.ArgumentParser(description="Li et al. (UWCNN) Physical Synthesis for Coralscapes")
    parser.add_argument("--gt_dir", default="gt_images", help="Path to clean radiance images")
    parser.add_argument("--depth_dir", default="depth_maps_giant", help="Path to 16-bit depth maps")
    parser.add_argument("--output_root", default="dataset", help="Path to save simulated dataset")
    parser.add_argument("--num_aug", type=int, default=1, help="Number of augmentations per image")
    
    args = parser.parse_args()
    
    # Jerlov Water Type Coefficients [B, G, R] (OpenCV order)
    # Based on type_9=[0.55, 0.46, 0.29] where 0.55 is Blue in MATLAB context
    water_types = {
        "7C": [0.5, 0.61, 0.62],
        "9C": [0.29, 0.46, 0.55]
    }
    
    # Create directory structure
    dirs = ["clear", "degraded", "depth", "metadata"]
    for d in dirs:
        os.makedirs(os.path.join(args.output_root, d), exist_ok=True)
        
    gt_paths = glob.glob(os.path.join(args.gt_dir, "*.png"))
    gt_paths.extend(glob.glob(os.path.join(args.gt_dir, "*.jpg")))
    
    print(f"Synthesizing turbidity for {len(gt_paths)} images...")
    
    for gt_path in tqdm(gt_paths):
        img_name = os.path.basename(gt_path)
        name_no_ext = os.path.splitext(img_name)[0]
        
        # Load Clean Radiance J
        J = cv2.imread(gt_path).astype(np.float32) / 255.0
        
        # Load Depth map d
        depth_path = os.path.join(args.depth_dir, name_no_ext + ".png")
        if not os.path.exists(depth_path):
            continue
            
        depth_16bit = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        # Normalize to [0, 1]
        d = depth_16bit.astype(np.float32) / 65535.0
        
        for i in range(args.num_aug):
            # Select random water type from Coastal 7C or 9C
            type_name = random.choice(list(water_types.keys()))
            selected_type = np.array(water_types[type_name], dtype=np.float32)
            
            # Augmentation parameters
            scene_depth = random.uniform(3.0, 5.0)
            visibility = random.uniform(0.5, 15.0)
            
            # Synthesis
            I, t = synthesize_underwater(J, d, selected_type, scene_depth, visibility)
            
            # Save files
            suffix = f"_{type_name}_sd{scene_depth:.1f}_v{visibility:.1f}"
            
            # Save clear (J), degraded (I), depth (d)
            cv2.imwrite(os.path.join(args.output_root, "clear", f"{name_no_ext}.png"), (J * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(args.output_root, "degraded", f"{name_no_ext}{suffix}.png"), (I * 255).astype(np.uint8))
            # Save depth as 16-bit to preserve geometry
            cv2.imwrite(os.path.join(args.output_root, "depth", f"{name_no_ext}.png"), depth_16bit)
            
            # Save metadata
            metadata = {
                "original_file": img_name,
                "water_type": type_name,
                "scene_depth": scene_depth,
                "visibility": visibility,
                "attenuation_vector": selected_type.tolist()
            }
            with open(os.path.join(args.output_root, "metadata", f"{name_no_ext}{suffix}.json"), "w") as f:
                json.dump(metadata, f, indent=4)

if __name__ == "__main__":
    main()

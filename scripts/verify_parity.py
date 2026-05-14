import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def verify_parity():
    print("--- UWCNN Physical Synthesis Parity Verification ---")
    
    # Check if we have at least one sample in dataset
    degraded_dir = "dataset/degraded"
    if not os.listdir(degraded_dir):
        print("No samples found in dataset/degraded for verification.")
        return
    
    sample_file = os.listdir(degraded_dir)[0]
    sample_path = os.path.join(degraded_dir, sample_file)
    
    # Load sample
    I = cv2.imread(sample_path)
    h, w, c = I.shape
    print(f"Final Image Shape: {I.shape} (Expected: H, W, 3)")
    
    # Load corresponding clear image
    # Note: Filename has suffix like _9C_sd3.0_v1.0.png
    base_name = sample_file.split("_")[0] # Assumes {site}_{seq}_{frame}_...
    # Re-extracting base name more carefully
    if "leftImg8bit" in sample_file:
        base_name = sample_file.split("leftImg8bit")[0] + "leftImg8bit"
    
    clear_path = os.path.join("dataset/clear", base_name + ".png")
    depth_path = os.path.join("dataset/depth", base_name + ".png")
    
    if os.path.exists(clear_path) and os.path.exists(depth_path):
        J = cv2.imread(clear_path)
        d = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        
        print(f"Clear Image Shape: {J.shape}")
        print(f"Depth Map Shape: {d.shape}")
        
        # Verify alignment
        if J.shape[:2] == I.shape[:2] == d.shape[:2]:
            print("SUCCESS: Image dimensions are perfectly aligned.")
        else:
            print("FAILURE: Dimension mismatch detected!")
            
        # Metrics between degraded and clear (just for logging)
        psnr_val = psnr(J, I)
        ssim_val = ssim(J, I, channel_axis=2)
        print(f"Metrics (Clear vs Degraded): PSNR={psnr_val:.2f}, SSIM={ssim_val:.4f}")
    else:
        print(f"Could not find matching clear/depth files for {sample_file}")

    print("--- Verification Complete ---")

if __name__ == "__main__":
    verify_parity()

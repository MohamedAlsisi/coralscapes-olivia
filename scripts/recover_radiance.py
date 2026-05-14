import os
import glob
import cv2
import numpy as np
from tqdm import tqdm
import argparse

def get_dark_channel(img, size=15):
    """
    Computes the dark channel using ONLY Blue and Green channels.
    img is BGR (OpenCV default). B=0, G=1, R=2.
    """
    # Use only B and G channels as requested
    bg_img = img[:, :, :2]
    min_img = np.min(bg_img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    dark_channel = cv2.erode(min_img, kernel)
    return dark_channel

def get_atmospheric_light(img, dark_channel):
    """
    Estimates atmospheric light from top 0.1% brightest pixels in dark channel.
    """
    h, w = dark_channel.shape
    num_pixels = h * w
    num_brightest = max(int(num_pixels * 0.001), 1)
    
    # Flatten and get indices of top 0.1% pixels
    dark_flat = dark_channel.flatten()
    indices = np.argpartition(dark_flat, -num_brightest)[-num_brightest:]
    
    # Of these pixels, find the one with the highest intensity in the original image
    img_flat = img.reshape(-1, 3)
    # Intensity can be mean or sum of channels
    intensities = np.mean(img_flat[indices], axis=1)
    best_idx = indices[np.argmax(intensities)]
    
    return img_flat[best_idx]

def get_transmission(img, A, size=15, omega=0.95):
    """
    Calculates transmission map using B/G channels.
    """
    norm_img = np.zeros_like(img)
    # Normalize by A for each channel
    for c in range(3):
        norm_img[:, :, c] = img[:, :, c] / A[c]
        
    # Get dark channel of normalized image (B/G only)
    transmission = 1 - omega * get_dark_channel(norm_img, size)
    return transmission

def white_balance(img):
    """
    Performs a simple Gray World white balance.
    """
    result = np.zeros_like(img)
    avg_b = np.mean(img[:, :, 0])
    avg_g = np.mean(img[:, :, 1])
    avg_r = np.mean(img[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    
    result[:, :, 0] = np.clip(img[:, :, 0] * (avg_gray / avg_b), 0, 255)
    result[:, :, 1] = np.clip(img[:, :, 1] * (avg_gray / avg_g), 0, 255)
    result[:, :, 2] = np.clip(img[:, :, 2] * (avg_gray / avg_r), 0, 255)
    return result

def recover_radiance(img_path, output_path, t_min=0.1):
    img = cv2.imread(img_path)
    if img is None:
        return
    
    img_float = img.astype(np.float32)
    
    # 1. Dark Channel (B/G only)
    dark_channel = get_dark_channel(img_float)
    
    # 2. Atmospheric Light
    A = get_atmospheric_light(img_float, dark_channel)
    
    # 3. Transmission
    t = get_transmission(img_float, A)
    t = np.clip(t, t_min, 1.0)
    
    # 4. Recover Scene Radiance J = (I - A) / t + A
    J = np.zeros_like(img_float)
    for c in range(3):
        J[:, :, c] = (img_float[:, :, c] - A[c]) / t + A[c]
    
    J = np.clip(J, 0, 255).astype(np.uint8)
    
    # 5. White Balance
    J_wb = white_balance(J)
    
    cv2.imwrite(output_path, J_wb)

def main():
    parser = argparse.ArgumentParser(description="Underwater Scene Radiance Recovery (UDCP)")
    parser.add_argument("--input_dir", default="/cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes/leftImg8bit", help="Path to raw images")
    parser.add_argument("--output_dir", default="gt_images", help="Path to save recovered images")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    img_exts = ['*.png', '*.jpg', '*.jpeg']
    img_paths = []
    for ext in img_exts:
        img_paths.extend(glob.glob(os.path.join(args.input_dir, "**", ext), recursive=True))
        
    print(f"Recovering radiance for {len(img_paths)} images...")
    for img_path in tqdm(img_paths):
        # Maintain filename structure (using flat directory for gt_images as requested)
        img_name = os.path.basename(img_path)
        output_path = os.path.join(args.output_dir, img_name)
        recover_radiance(img_path, output_path)

if __name__ == "__main__":
    main()

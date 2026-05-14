import os
import argparse
import glob
import torch
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

def generate_depth_maps(input_dir, output_dir, model_id):
    """
    Generates high-resolution depth maps using Depth Anything V2 Giant.
    Optimized for H200 (fp16, CUDA).
    Output: 16-bit PNGs where 0.0 is closest and 1.0 is furthest.
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize model and processor
    print(f"Loading model: {model_id}")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_id, 
        torch_dtype=torch.float16,
        trust_remote_code=True
    ).to("cuda")
    model.eval()
    
    # Get image paths recursively
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))
        image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext.upper()), recursive=True))
    
    if not image_paths:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_paths)} images. Processing...")

    for img_path in tqdm(image_paths, desc="Generating Depth Maps"):
        try:
            # Load image
            image = Image.open(img_path).convert("RGB")
            original_width, original_height = image.size
            
            # Prepare image for model
            inputs = processor(images=image, return_tensors="pt").to("cuda")
            
            # Inference
            with torch.no_grad():
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(**inputs)
                    # Depth Anything V2 predicts relative disparity (higher values are closer)
                    predicted_disparity = outputs.predicted_depth
                
            # Interpolate to original size
            prediction = torch.nn.functional.interpolate(
                predicted_disparity.unsqueeze(1),
                size=(original_height, original_width),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            
            # Move to CPU and numpy
            disp = prediction.float().cpu().numpy()
            
            # Normalization logic:
            # The model predicts disparity (higher = closer).
            # The user wants 0.0 = closest, 1.0 = furthest.
            # 1. Normalize disparity to [0, 1] -> 0 is far, 1 is close
            disp_min = disp.min()
            disp_max = disp.max()
            
            if disp_max > disp_min:
                normalized_disparity = (disp - disp_min) / (disp_max - disp_min)
            else:
                normalized_disparity = np.zeros_like(disp)
            
            # 2. Convert to depth: normalized_depth = 1.0 - normalized_disparity
            # Now 0.0 is closest (was 1.0 in disparity) and 1.0 is furthest (was 0.0 in disparity)
            normalized_depth = 1.0 - normalized_disparity
                
            # Convert to 16-bit for PNG storage (0-65535)
            # 0.0 (closest) -> 0
            # 1.0 (furthest) -> 65535
            depth_16bit = (normalized_depth * 65535.0).astype(np.uint16)
            
            # Save as PNG
            filename = os.path.basename(img_path)
            name, _ = os.path.splitext(filename)
            output_path = os.path.join(output_dir, f"{name}.png")
            
            cv2.imwrite(output_path, depth_16bit)
            
        except Exception as e:
            print(f"\nError processing {img_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 16-bit depth maps using Depth Anything V2 Giant")
    parser.add_argument("--input_dir", default="coralscapes_images/", help="Directory containing input images")
    parser.add_argument("--output_dir", default="depth_maps_giant/", help="Directory to save depth maps")
    parser.add_argument("--model", default="depth-anything/Depth-Anything-V2-Giant-hf", help="Model ID on HuggingFace")
    
    args = parser.parse_args()
    generate_depth_maps(args.input_dir, args.output_dir, args.model)

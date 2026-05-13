import matplotlib.pyplot as plt
from datasets import load_dataset
import os

def main():
    print("Loading dataset...")
    dataset = load_dataset(
        "EPFL-ECEO/coralscapes", 
        cache_dir="/cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw",
        split="test",
        streaming=True
    )
    
    # create assets folder to hold outputs
    os.makedirs("assets", exist_ok=True)
    
    ds_iter = iter(dataset)
    
    # Save the first 3 samples
    for i in range(3):
        sample = next(ds_iter)
        img = sample["image"]
        lbl = sample["label"]
        
        # Create a side-by-side plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        axes[0].imshow(img)
        axes[0].set_title("Original RGB Image")
        axes[0].axis("off")
        
        axes[1].imshow(lbl)
        axes[1].set_title("Ground Truth Segmentation Label")
        axes[1].axis("off")
        
        out_path = f"assets/sample_viz_{i+1}.png"
        plt.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"Successfully saved {out_path}")
        
    print("Done! You can view the saved images in your file explorer.")

if __name__ == "__main__":
    main()

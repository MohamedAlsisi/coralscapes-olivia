import sys
import os
# Add parent directory to path so coralscapesScripts can be imported
sys.path.append(os.path.dirname(os.path.abspath(os.getcwd())))

import torch
import albumentations as A
import matplotlib.pyplot as plt
import numpy as np

from coralscapesScripts.datasets.dataset import Coralscapes
from coralscapesScripts.io import setup_config
from coralscapesScripts.visualization import denormalize_image, color_label

# Set a seed so we get the same images if we run it multiple times, for consistency
np.random.seed(42)

# Load config
cfg_base_path = '../configs/base.yaml'
cfg = setup_config('../configs/dpt-dinov2-giant_lora_v2.yaml', cfg_base_path)

# Build transforms
transforms = {}
for split in cfg.augmentation:
    transforms[split] = A.Compose(
        [
            getattr(A, transform_name)(**transform_params) for transform_name, transform_params
                                                                 in cfg.augmentation[split].items()
        ]
    )

train_dataset = Coralscapes(root = cfg.data.root, split = 'train', transform = transforms["train"])

os.makedirs("../assets", exist_ok=True)

# Generate 3 random samples
n = 3
fig, ax = plt.subplots(n, 2, figsize=(10, 4 * n))

for i in range(n):
    # Pick a random index
    idx = np.random.randint(0, len(train_dataset))
    image, label = train_dataset[idx]
    
    label_colors = color_label(label)
    if(np.min(image) < 0):
        image = denormalize_image(image)
    image = image.transpose(1, 2, 0) # C, H, W to H, W, C

    ax[i, 0].imshow(image)
    ax[i, 0].set_title(f"Augmented Image {idx}")
    ax[i, 0].axis("off")

    ax[i, 1].imshow(image)
    ax[i, 1].imshow(label_colors, alpha=0.5)
    ax[i, 1].set_title(f"Augmented Segmentation")
    ax[i, 1].axis("off")

plt.tight_layout()
out_path = "../assets/augmented_samples.png"
plt.savefig(out_path, bbox_inches="tight", dpi=150)
print(f"Saved figure to {os.path.abspath(out_path)}")

"""
Underwater Color Restoration Experiment
========================================
Uses Depth Anything V2 to estimate per-pixel depth, then applies physics-based
underwater color attenuation correction (inspired by Berman et al. TPAMI 2020).

Pipeline:
  1. Sample 20 val images containing rare/dead classes
  2. Estimate depth with Depth Anything V2
  3. Restore colors using exponential attenuation model
  4. Run DPT segmentation on original + restored
  5. Save side-by-side comparison grids

Usage:
  python scripts/color_restoration_experiment.py \
      --data-root /cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes \
      --checkpoint /cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/checkpoints/model_checkpoints/dpt-dinov2-giant_lora_run/model_best \
      --output-dir /cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/experiments/color_restoration \
      --n-images 20
"""

import os
import json
import argparse
import random
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# ─────────────────────────────────────────────────────────────────────
# Underwater physics constants (from Akkaynak & Treibitz 2018 / Berman 2020)
# Typical attenuation coefficients β (m⁻¹) for clear tropical water
# Red attenuates fastest, then green, blue is most persistent.
# ─────────────────────────────────────────────────────────────────────
BETA_RGB = np.array([0.35, 0.08, 0.03])  # [beta_R, beta_G, beta_B]

# Coralscapes depth statistics (from dataset paper)
# Distance camera-to-seabed: 0.5m to 5m, typical ~1-2m
DEPTH_MIN_M = 0.5   # closest objects
DEPTH_MAX_M = 5.0   # deepest background

# Background / veiling light estimation (typical tropical water background)
# We estimate it as a percentile of the blue channel
VEILING_LIGHT_PERCENTILE = 99


def parse_args():
    parser = argparse.ArgumentParser(description="Underwater color restoration experiment")
    parser.add_argument("--data-root", type=str,
                        default="/cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes",
                        help="Root directory of the Coralscapes dataset")
    parser.add_argument("--checkpoint", type=str,
                        default="/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/checkpoints/model_checkpoints/dpt-dinov2-giant_lora_run/model_best",
                        help="Path to DPT model checkpoint")
    parser.add_argument("--output-dir", type=str,
                        default="/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/experiments/color_restoration",
                        help="Directory to save output visualizations")
    parser.add_argument("--n-images", type=int, default=20,
                        help="Number of images to process")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth-model", type=str,
                        default="depth-anything/Depth-Anything-V2-Small-hf",
                        help="HuggingFace model ID for Depth Anything V2")
    parser.add_argument("--no-dpt", action="store_true",
                        help="Skip DPT inference (depth + color restoration only)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────
# Color restoration
# ─────────────────────────────────────────────────────────────────────

def estimate_veiling_light(img_rgb: np.ndarray) -> np.ndarray:
    """
    Estimate the veiling light (background glow) per channel.
    Uses the high percentile of each channel as a proxy —
    the brightest regions are most dominated by scattered background light.
    """
    vl = np.array([
        np.percentile(img_rgb[:, :, 0], VEILING_LIGHT_PERCENTILE),
        np.percentile(img_rgb[:, :, 1], VEILING_LIGHT_PERCENTILE),
        np.percentile(img_rgb[:, :, 2], VEILING_LIGHT_PERCENTILE),
    ], dtype=np.float64)
    return vl


def restore_colors(img_rgb: np.ndarray, depth_map: np.ndarray,
                   beta_rgb: np.ndarray = BETA_RGB,
                   depth_min: float = DEPTH_MIN_M,
                   depth_max: float = DEPTH_MAX_M) -> np.ndarray:
    """
    Physics-based underwater color restoration.

    Model (simplified Beer-Lambert):
        I_observed = J * exp(-beta * d) + B * (1 - exp(-beta * d))

    Solving for J (the true scene color):
        J = (I_observed - B) / exp(-beta * d) + B
          = (I_observed - B) * exp(beta * d) + B

    where:
        I_observed: observed RGB pixel [0,1]
        J:          restored RGB pixel [0,1]
        B:          veiling light (background color) per channel
        beta:       per-channel attenuation coefficient (m⁻¹)
        d:          depth in metres

    Args:
        img_rgb:   H×W×3 uint8 image
        depth_map: H×W float32 relative depth (0=near, 1=far)
        beta_rgb:  attenuation coefficients [R, G, B]
        depth_min: physical depth at depth_map=0 (metres)
        depth_max: physical depth at depth_map=1 (metres)

    Returns:
        H×W×3 uint8 restored image
    """
    img = img_rgb.astype(np.float64) / 255.0

    # Scale relative depth → physical depth in metres
    depth_phys = depth_min + (depth_map.astype(np.float64)) * (depth_max - depth_min)
    depth_phys = depth_phys[:, :, np.newaxis]  # H×W×1

    # Estimate veiling light
    B = estimate_veiling_light(img)  # (3,)
    B = B[np.newaxis, np.newaxis, :]  # 1×1×3

    # Compute per-channel attenuation
    beta = beta_rgb[np.newaxis, np.newaxis, :]  # 1×1×3
    transmission = np.exp(-beta * depth_phys)   # H×W×3

    # Invert the attenuation model
    J = (img - B) / np.clip(transmission, 0.05, 1.0) + B

    # Clip and convert back to uint8
    J = np.clip(J, 0.0, 1.0)
    return (J * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────
# Dataset helpers
# ─────────────────────────────────────────────────────────────────────

def collect_val_images(data_root: str) -> list[dict]:
    """Collect all validation images with their corresponding label paths."""
    img_dir = Path(data_root) / "leftImg8bit" / "val"
    lbl_dir = Path(data_root) / "gtFine" / "val"

    samples = []
    for site in sorted(img_dir.iterdir()):
        for img_path in sorted(site.glob("*_leftImg8bit.png")):
            stem = img_path.stem.replace("_leftImg8bit", "")
            site_name = site.name
            lbl_path = lbl_dir / site_name / f"{stem}_gtFine.png"
            if lbl_path.exists():
                samples.append({"image": str(img_path), "label": str(lbl_path)})

    return samples


def colorize_mask(mask: np.ndarray, id2color: dict) -> np.ndarray:
    """Convert class ID mask to RGB visualization."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in id2color.items():
        rgb[mask == cls_id] = color
    return rgb


# ─────────────────────────────────────────────────────────────────────
# DPT inference
# ─────────────────────────────────────────────────────────────────────

def load_dpt_model(checkpoint_path: str, data_root: str, device: torch.device):
    """Load DPT DINOv2-Giant with LoRA weights from checkpoint."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "benchmark_runs"))
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from coralscapesScripts.datasets.dataset import Coralscapes
    from coralscapesScripts.segmentation.models.dinov2 import DPTDinov2ForSemanticSegmentation
    from peft import PeftModel
    import torch

    # Load class info
    tmp_ds = Coralscapes(root=data_root, split='val', transform=None)
    N_classes = tmp_ds.N_classes
    id2label = tmp_ds.id2label
    label2id = tmp_ds.label2id

    print(f"  Loaded {N_classes} classes")

    # Build model
    model = DPTDinov2ForSemanticSegmentation.from_pretrained(
        "facebook/dinov2-giant",
        num_labels=N_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Load checkpoint
    print(f"  Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model, tmp_ds


def run_dpt_inference(model, img_pil: Image.Image, device: torch.device) -> np.ndarray:
    """Run DPT segmentation and return class ID map."""
    from torchvision import transforms as T

    transform = T.Compose([
        T.Resize((518, 518)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        logits = output.logits if hasattr(output, "logits") else output
        logits = F.interpolate(logits, size=(img_pil.height, img_pil.width),
                               mode="bilinear", align_corners=False)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()
    return pred


# ─────────────────────────────────────────────────────────────────────
# Main experiment
# ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    restored_dir = output_dir / "restored_images"
    restored_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── 1. Load class info ────────────────────────────────────────────
    with open(Path(args.data_root) / "classes.json") as f:
        name2id = json.load(f)
    with open(Path(args.data_root) / "colors.json") as f:
        name2color = json.load(f)

    id2color = {0: (255, 255, 255)}  # background/unlabeled = white
    for name, cls_id in name2id.items():
        color = name2color.get(name, [128, 128, 128])
        id2color[cls_id] = tuple(color)

    id2name = {0: "unlabeled"}
    for name, cls_id in name2id.items():
        id2name[cls_id] = name

    # Rare / "dead" classes we care about most
    rare_classes = {"anemone", "sea urchin", "crown of thorn", "clam",
                    "sea cucumber", "sponge", "seagrass", "trash"}
    rare_ids = {name2id[n] for n in rare_classes if n in name2id}
    print(f"Rare class IDs: {rare_ids}")

    # ── 2. Load val images ───────────────────────────────────────────
    print("Collecting val images...")
    samples = collect_val_images(args.data_root)
    print(f"  Found {len(samples)} val images")

    # Prefer images that contain rare classes
    def has_rare(sample):
        mask = np.array(Image.open(sample["label"]))
        return any((mask == rid).any() for rid in rare_ids)

    print("Filtering for images containing rare classes...")
    rare_samples = [s for s in samples if has_rare(s)]
    other_samples = [s for s in samples if not has_rare(s)]
    print(f"  {len(rare_samples)} images with rare classes, {len(other_samples)} without")

    # Take as many rare images as possible, fill rest with random
    chosen = rare_samples[:args.n_images]
    if len(chosen) < args.n_images:
        needed = args.n_images - len(chosen)
        chosen += random.sample(other_samples, min(needed, len(other_samples)))
    random.shuffle(chosen)
    print(f"  Selected {len(chosen)} images for experiment")

    # ── 3. Load Depth Anything V2 ────────────────────────────────────
    print(f"\nLoading Depth Anything V2: {args.depth_model}")
    depth_processor = AutoImageProcessor.from_pretrained(args.depth_model)
    depth_model = AutoModelForDepthEstimation.from_pretrained(args.depth_model).to(device)
    depth_model.eval()
    print("  Done.")

    # ── 4. Load DPT ──────────────────────────────────────────────────
    dpt_model = None
    if not args.no_dpt and Path(args.checkpoint).exists():
        print(f"\nLoading DPT model from: {args.checkpoint}")
        try:
            dpt_model, tmp_ds = load_dpt_model(args.checkpoint, args.data_root, device)
            print("  Done.")
        except Exception as e:
            print(f"  WARNING: Could not load DPT model: {e}")
            print("  Will run depth + color restoration only.")
    else:
        print("  Skipping DPT inference (no_dpt flag or checkpoint not found)")

    # ── 5. Process each image ─────────────────────────────────────────
    print(f"\nProcessing {len(chosen)} images...")

    for idx, sample in enumerate(chosen):
        img_path = sample["image"]
        lbl_path = sample["label"]
        stem = Path(img_path).stem.replace("_leftImg8bit", "")
        print(f"  [{idx+1}/{len(chosen)}] {stem}")

        img_pil = Image.open(img_path).convert("RGB")
        img_np = np.array(img_pil)
        gt_mask = np.array(Image.open(lbl_path))

        # ── Depth estimation ─────────────────────────────────────────
        depth_inputs = depth_processor(images=img_pil, return_tensors="pt")
        depth_inputs = {k: v.to(device) for k, v in depth_inputs.items()}
        with torch.no_grad():
            depth_outputs = depth_model(**depth_inputs)
            depth_raw = depth_outputs.predicted_depth.squeeze().cpu().numpy()

        # Depth Anything returns INVERSE depth (closer = higher value)
        # Invert and normalize to [0, 1] so 0=near, 1=far
        depth_inv = depth_raw - depth_raw.min()
        depth_inv = depth_inv / (depth_inv.max() + 1e-8)
        depth_norm = 1.0 - depth_inv  # now 0=near, 1=far

        # Resize depth to match image
        depth_resized = np.array(
            Image.fromarray(depth_norm.astype(np.float32)).resize(
                (img_np.shape[1], img_np.shape[0]), Image.BILINEAR
            )
        )

        # ── Color restoration ─────────────────────────────────────────
        img_restored_np = restore_colors(img_np, depth_resized)
        img_restored_pil = Image.fromarray(img_restored_np)
        img_restored_pil.save(restored_dir / f"{stem}_restored.png")

        # ── DPT inference ─────────────────────────────────────────────
        pred_orig = None
        pred_rest = None
        if dpt_model is not None:
            try:
                pred_orig = run_dpt_inference(dpt_model, img_pil, device)
                pred_rest = run_dpt_inference(dpt_model, img_restored_pil, device)
            except Exception as e:
                print(f"    DPT inference failed: {e}")

        # ── Visualization ─────────────────────────────────────────────
        n_cols = 5 if (pred_orig is not None) else 3
        fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 6))

        # Original image
        axes[0].imshow(img_np)
        axes[0].set_title("Original", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        # Depth map
        depth_disp = axes[1].imshow(depth_resized, cmap="plasma")
        axes[1].set_title("Depth (Depth-Anything V2)", fontsize=12, fontweight="bold")
        axes[1].axis("off")
        plt.colorbar(depth_disp, ax=axes[1], fraction=0.046, pad=0.04)

        # Restored image
        axes[2].imshow(img_restored_np)
        axes[2].set_title("Restored (Physics-based)", fontsize=12, fontweight="bold")
        axes[2].axis("off")

        # Segmentation panels
        if pred_orig is not None:
            # Ground truth mask
            gt_rgb = colorize_mask(gt_mask, id2color)
            axes[3].imshow(gt_rgb)
            axes[3].set_title("GT Label", fontsize=12, fontweight="bold")
            axes[3].axis("off")

            # Prediction on original
            pred_orig_rgb = colorize_mask(pred_orig, id2color)
            pred_rest_rgb = colorize_mask(pred_rest, id2color)

            # Blend predictions over images
            orig_blend = (0.5 * img_np + 0.5 * pred_orig_rgb).astype(np.uint8)
            rest_blend = (0.5 * img_restored_np + 0.5 * pred_rest_rgb).astype(np.uint8)

            axes[3].imshow(orig_blend)
            axes[3].set_title("DPT on Original", fontsize=12, fontweight="bold")
            axes[3].axis("off")

            axes[4].imshow(rest_blend)
            axes[4].set_title("DPT on Restored", fontsize=12, fontweight="bold")
            axes[4].axis("off")

            # Compute which rare classes appear in GT vs. predictions
            gt_rare = {id2name.get(r, str(r)) for r in rare_ids if (gt_mask == r).any()}
            pred_orig_rare = {id2name.get(r, str(r)) for r in rare_ids if (pred_orig == r).any()}
            pred_rest_rare = {id2name.get(r, str(r)) for r in rare_ids if (pred_rest == r).any()}
            info = (f"GT rare: {gt_rare or '∅'}\n"
                    f"Pred(orig) rare: {pred_orig_rare or '∅'}\n"
                    f"Pred(rest) rare: {pred_rest_rare or '∅'}")
            fig.text(0.5, 0.01, info, ha="center", fontsize=9,
                     bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

        # Title with rare class presence in GT
        gt_rare_names = [id2name.get(r, str(r)) for r in rare_ids if (gt_mask == r).any()]
        title = f"{stem}"
        if gt_rare_names:
            title += f"\n⭐ Rare classes in GT: {', '.join(gt_rare_names)}"
        fig.suptitle(title, fontsize=11, y=1.01)

        plt.tight_layout()
        save_path = output_dir / f"{stem}_comparison.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {save_path.name}")

    print(f"\n✅ Done! All results saved to: {output_dir}")
    print(f"   Restored images: {restored_dir}")
    print("\nNext steps:")
    print("  1. Inspect comparison images visually")
    print("  2. Check if DPT predicts more rare classes on restored images")
    print("  3. If promising, add restoration as a pre-processing step in the training pipeline")


if __name__ == "__main__":
    main()

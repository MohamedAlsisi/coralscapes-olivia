# Technical Report: Task 1 - Giant-Scale Depth Mapping

## 1. Objective
The primary goal of Task 1 is to establish a high-precision spatial foundation for the "High-Fidelity Turbidity Synthesis" strategy. By generating accurate depth maps, we enable subsequent phases like **Optical Simulation** (Jerlov 9C Attenuation) and **Forward Scattering** (depth-dependent blur), which require precise distance information for every pixel in the coral reef scenes.

## 2. Model Selection: Depth Anything V2
We utilized the `depth-anything/Depth-Anything-V2-Large-hf` model from the Hugging Face `transformers` library.
*   **Why Large?** While the "Giant" variant offers higher parameter counts, the "Large" variant is publicly available and provides exceptional precision for complex coral structures without requiring gated access.
*   **Performance**: On an H200, it processes approximately 6.5 images per second.

## 3. Implementation Details

### 3.1 Hardware Optimization (H200 & CUDA)
To leverage the **NVIDIA H200** GPU:
*   **Precision**: The script uses `torch.float16` and `torch.autocast`. This reduces VRAM footprint and accelerates inference via Tensor Cores.
*   **Memory Management**: The script handles high-resolution images by utilizing the H200's large VRAM.

### 3.2 Normalization Logic (0.0=Closest, 1.0=Furthest)
Depth Anything predicts **relative disparity** (inverse depth). 
*   **The Problem**: In raw disparity maps, higher values represent pixels closer to the camera.
*   **The Solution**: We implemented a two-step normalization:
    1.  Normalize raw output to `[0, 1]` (where 1.0 is closest).
    2.  Invert the range: `normalized_depth = 1.0 - normalized_disparity`.
*   **Result**: The final map consistently maps the closest coral branch to `0.0` and the furthest visible point to `1.0`.

### 3.3 High-Precision Storage (16-bit PNG)
Standard 8-bit images (0-255) cause "banding" in depth-dependent effects.
*   **Format**: We save as **16-bit PNGs**.
*   **Scaling**: The `[0.0, 1.0]` depth values are scaled to the `uint16` range `[0, 65535]`.

## 4. Deployment Architecture
*   **Script**: `scripts/generate_depth_maps.py`
*   **Runner**: `workdir/gen_depth_giant.sh`
*   **Data Path**: `/cluster/projects/nn10058k/alsisi/datasets/coralscapes_raw/coralscapes/leftImg8bit`

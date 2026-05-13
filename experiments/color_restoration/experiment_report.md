# Experiment: Qualitative Assessment of Physics-Based Color Restoration

**Experiment title:**
Qualitative Assessment of Physics-Based Color Restoration (Haze-Lines Inspired) for Pre-processing

**What are you testing?**
Testing whether applying a physics-based color restoration algorithm to correct wavelength attenuation (mimicking the Haze-Lines method) improves the visual clarity of underwater images for our segmentation pipeline.

**Goal:**
What question should this experiment answer?
*Does mathematically restoring the heavily attenuated red and yellow channels in underwater imagery make features of rare/difficult classes (like anemones and sea urchins) more distinguishable, potentially bringing them closer to the terrestrial distribution that the DINOv2 backbone was pre-trained on?*

**Assumptions / constraints:**
*   **Model Version:** Depth Anything V2 (Small) is used to estimate the required depth maps.
*   **Dataset Version:** Coralscapes validation split.
*   **Assumptions:** DINOv2-Giant struggles with rare classes partly because the heavy blue/green underwater tint is "out-of-distribution" compared to its terrestrial pre-training data. We assume that relative depth from Depth Anything V2 is sufficient to approximate physical depth (0.5m - 5.0m) for the Beer-Lambert attenuation inversion.
*   **Limitations:** This is a small-scale qualitative test (5 images) purely to build intuition, not a full quantitative benchmark on the entire dataset.

**Methodology:**
*   **Step 1:** Select a small subset of 5 images from the validation split that are known to contain rare/dead classes (e.g., anemone, sea urchin, clam).
*   **Step 2:** Pass the original RGB images through Depth Anything V2 to extract per-pixel relative depth maps.
*   **Step 3:** Estimate the background veiling light (using the 99th percentile of each color channel) and invert the exponential attenuation model to restore the RGB channels based on the depth map.
*   **Step 4:** Generate side-by-side visual grids containing the Original Image, the Depth Map, and the Restored Image.
*   **Step 5:** Manually inspect the grids to determine if color restoration successfully recovers lost terrestrial-like features without introducing excessive artifacts.

**Results and conclusion:**
*(To be filled in after visual inspection of the output images)*
*   **Visual Analysis:** [e.g., Did the anemones become more visible? Was the background noise amplified too much?]
*   **Conclusion:** [e.g., The method shows promise and should be integrated as a pre-processing transform for a full DPT training run, OR the method introduces too much noise and should be discarded.]

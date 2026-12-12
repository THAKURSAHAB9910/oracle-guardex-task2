# Task Explanation — ORACLE (Candidate Guide)

*Use this summary to understand every part of ORACLE so you can explain and rewrite it in your own words.*

## What Problem Does ORACLE Solve?
Given a single photograph containing several apples and oranges (potentially touching, at different sizes, or alongside unrelated objects), ORACLE finds each fruit individually, draws a box around it, labels it as `apple` or `orange`, counts how many of each exist, and flags anything it is unsure about (`ambiguous` or `unknown`). It does all of this **without any neural networks or pretrained AI models**.

## How ORACLE Works (Step by Step)

### 1. Learning from Examples (`exemplars.py`)
Instead of using a pretrained detector, you show ORACLE a few examples of apples and oranges—either by drawing boxes around them in the image or by pointing to folders of cropped fruit photos. For each example crop, ORACLE separates the fruit from its background by comparing pixel colors against the crop's outer border.

### 2. Finding Candidate Fruit Regions (`proposals.py`)
Checking every possible box across an image (sliding window) is slow on a CPU. Instead, ORACLE uses a **coarse-to-fine** search:
- It creates a multi-scale image pyramid and looks for candidate objects using three classical cues:
  1. **Saliency**: pixels whose Lab color differs strongly from the image background.
  2. **Exemplar Backprojection**: regions whose HSV colors resemble your chosen examples.
  3. **Edges**: closed Canny edge contours.
- **Splitting Touching Fruits**: If two oranges touch, a simple contour merges them into one blob. ORACLE computes a **distance transform** (how far each pixel is from the edge of the blob) to find the center peaks of each fruit, then splits the blob cleanly along the neck between those peaks.

### 3. Building Visual Fingerprints (`descriptors.py`)
For each candidate region, ORACLE extracts a 6-part classical fingerprint:
- **HSV & Lab Color Histograms**: capture hue, saturation, and chromaticity (with brightness normalization so lighting changes hurt less).
- **Uniform LBP (Local Binary Patterns)**: measures fine surface texture—useful because orange peel is dimpled while apple skin is smoother.
- **HOG (Histogram of Oriented Gradients)**: captures edge/shading structure (like stems and roundness).
- **Shape & Hu Moments**: measures circularity, solidity, and scale/rotation-invariant shape moments.

### 4. Adaptive Weighting & Scoring (`adaptive_matcher.py`)
Not all features are equally helpful for every photo. ORACLE automatically inspects your examples to see which descriptors best separate apples from oranges while staying consistent within each class (a Fisher-like discrimination/reliability ratio). It assigns higher weights to the most reliable, separating cues.

When scoring a candidate, ORACLE compares it against **all** your examples (not just an average), so it can recognize both red and green apples if you provided examples of both. It blends an arithmetic and geometric average of feature similarities so that a strong mismatch on an important cue (e.g., a bright blue object) pulls the score down instead of being hidden.

### 5. Duplicate Suppression & Open-World Gating (`postprocess.py`)
- **Unknown Rejection**: If the best class score is below a threshold (`0.45`), the object is labeled `unknown` instead of forcing an `apple` or `orange` label.
- **Ambiguous Flagging**: If `apple` and `orange` scores are too close (difference `< 0.07`), it is labeled `ambiguous`.
- **No Double Counting**: Non-Maximum Suppression (NMS) and containment checks remove overlapping boxes or small inner highlights so each fruit is counted once.

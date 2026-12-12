# Plan of Action — ORACLE (Guardex Task 2)

## 1. Objective
Detect, individually localize, and classify 4–5 apples and 4–5 oranges in an arbitrary photograph using **classical computer vision only**, while supporting open-world unknown rejection and ambiguity handling.

## 2. Architecture & Module Breakdown
1. **Configuration (`oracle/config.py`)**: Centralize resolution-normalized thresholds, pyramid scales, descriptor bin counts, and open-world gating parameters.
2. **Exemplar Acquisition (`oracle/exemplars.py`)**:
   - Interactive multi-box ROI selection (`cv2.selectROIs`) or batch loading from crop directories.
   - Automatic border-vs-center Lab foreground segmentation for clean exemplar masking.
3. **Coarse-to-Fine Candidate Proposals (`oracle/proposals.py`)**:
   - Downscale large images to a CPU-friendly working resolution (`max_working_dim = 960`) while preserving exact coordinate mapping back to the original image.
   - Multi-scale pyramid (`1.0`, `0.707`, `0.5`) combining:
     - Color-agnostic Lab border-saliency + Otsu thresholding.
     - Exemplar-guided HSV backprojection.
     - Auto-Canny edge closure.
   - Split touching/overlapping fruits using distance-transform local maxima + power-diagram partitioning.
   - Refine non-split proposals at high resolution and verify boundary edge support.
4. **Visual Fingerprints (`oracle/descriptors.py`)**:
   - Masked 2D HSV histogram + 2D Lab $(a^*, b^*)$ + illumination-normalized $L^*$ histogram.
   - Vectorized 59-bin Uniform LBP on canonical $64 \times 64$ patches (peel texture).
   - Vectorized HOG (gradients/stem/shading structure).
   - First 4 log-Hu moments + circularity, solidity, and extent.
5. **Adaptive Matching & Evidence (`oracle/adaptive_matcher.py`)**:
   - Learn per-feature weights directly from the exemplars' Fisher-like discrimination and intra-class reliability.
   - Preserve multi-modal appearances via top-$k$ nearest-exemplar matching per class.
   - Combine per-feature similarities with a hybrid arithmetic-geometric pool to penalize severe mismatches on key cues.
6. **Post-Processing & Open-World Gating (`oracle/postprocess.py`)**:
   - Reject weak matches as `unknown` (`score < unknown_score_threshold`).
   - Flag close class scores as `ambiguous` (`margin < ambiguity_margin`).
   - Apply class-agnostic IoU NMS and containment suppression so each instance is counted once.
7. **Pipeline, Visualization & CLI (`oracle/pipeline.py`, `oracle/visualize.py`, `run_oracle.py`)**:
   - Render annotated copies without altering the input image, export JSON/CSV reports, and verify via `tests/test_oracle_synthetic.py`.

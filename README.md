# ORACLE — Open-world Recognition through Adaptive Classical Learning and Evidence

ORACLE is a **100% classical computer vision** fruit detection and classification pipeline built for **Guardex Task 2**. Given an arbitrary photograph and user-selected or directory-provided exemplars (`apple`, `orange`), ORACLE locates, separates, classifies, and counts individual fruit instances while rejecting unknown objects and flagging ambiguous matches.

## Compliance Guarantees
- **Classical CV only**: Uses OpenCV, NumPy, and SciPy only.
- **No prohibited models**: Zero YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, CLIP, pretrained weights, embeddings, or cloud APIs.
- **No hardcoding**: No fixed fruit positions, expected counts, or image-specific rules.
- **Original input preserved**: All annotations and outputs are written to new files; the input image is never modified.

## Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Dependencies (`requirements.txt`)
- `numpy>=1.26.0`: Array math, vectorized Uniform LBP, HOG, and power-diagram instance splitting.
- `opencv-python>=4.9.0`: Image I/O, color-space transforms (HSV, CIE Lab), Canny/Sobel edges, morphology, Hu moments, interactive ROI selection (`cv2.selectROIs`), and annotation rendering.
- `scipy>=1.12.0`: Fast C-level `maximum_filter` for distance-transform peak detection.

## Usage

### 1. Interactive Exemplar Selection (Recommended for a new photograph)
```powershell
python run_oracle.py --image path\to\photo.jpg --output-dir outputs --show
```
- Draw bounding boxes around one or more **apple** exemplars (`SPACE`/`ENTER` to confirm each box, `ESC` when finished).
- Repeat for **orange** exemplars.

### 2. Reference Crop Directories
```powershell
python run_oracle.py --image path\to\photo.jpg --apple-crops path\to\apples --orange-crops path\to\oranges --output-dir outputs
```

### 3. Phone / Browser Camera & Upload UI
Start the local web server (reachable from your phone on the same Wi-Fi):
```powershell
uvicorn web_app:app --host 0.0.0.0 --port 8000
```
Open `http://<your-PC-local-IP>:8000` on your phone, capture or upload a photo, draw 1+ Apple and Orange exemplar boxes with your finger, and tap **Run ORACLE**. Each capture records the original input, annotated PNG, JSON, and CSV under `captures/<timestamp>_<name>/`.

### Optional Flags
- `--unknown-thresh 0.45`: Minimum confidence score required to accept a known class (below this is marked `unknown`).
- `--ambiguity-margin 0.07`: Minimum margin between top-2 class scores (below this is marked `ambiguous`).
- `--hide-unknown`: Omit `unknown` boxes from the rendered output image (still recorded in JSON/CSV).
- `--show`: Display the annotated output in an OpenCV window.

## Outputs
For an input `<name>.jpg`, ORACLE writes to `--output-dir`:
- `<name>_oracle.png`: Annotated copy with per-instance boxes, IDs, labels, scores, and summary counts.
- `<name>_oracle.json`: Full structured report including per-feature similarities, adaptive feature weights, counts, and runtime.
- `<name>_oracle.csv`: Tabular per-instance detections (`id`, `label`, `score`, `x`, `y`, `w`, `h`, class scores, margin, uncertainty flag).

## Verification
Run the automated test suite:
```powershell
pip install pytest
python -m pytest -v
```

---

## Practical Real-World Implementation & Edge Deployment
ORACLE is designed for **zero-training, day-one deployment** on CPU-only edge devices (line cameras, industrial PCs, Raspberry Pi / x86 mini-PCs) when a new SKU or produce variety arrives without labeled training data:

1. **Multi-Modal Exemplar Registration**: Register 1–3 visual exemplars per distinct appearance mode (e.g., both red-striped and yellow-green apples) via interactive ROI selection (`run_oracle.py`), crop folders (`--apple-crops` / `--orange-crops`), or the mobile touch UI (`web_app.py`).
2. **Textured & Multi-Surface Robustness**: Center-surround Lab saliency + exemplar HSV backprojection + distance-transform peak splitting separate touching items on real wooden, metallic, or conveyor-belt backgrounds.
3. **Open-World Quality & Foreign-Object Gating**: Non-matching objects (mugs, towels, packaging, or unknown items) are automatically rejected as `unknown`, while borderline matches are flagged `ambiguous` for human review.
4. **Audit & Traceability**: Every run records the untouched input image, annotated PNG, per-instance JSON (with per-feature similarity breakdowns and adaptive weights), and CSV for downstream MES/QA logging.

### Real-Photo Benchmark (`inputs/guardex_task2_input.jpg`, `1024×768`, CPU)
- **Detection**: `TP=9/10`, `FP=1`, `FN=1` (**Precision `0.9000`**, **Recall `0.9000`**, **F1 `0.9000`**, **Mean IoU `0.7565`**)
- **Classification Accuracy**: **`100%`** (`Apple: 5`, `Orange: 5`, `Total: 10`)
- **Unknown Clutter Rejection**: `7` background regions rejected (`0` background false positives from cup, towel, or glare)
- **Baseline Comparison**: Beats single-scale Lab Otsu + mean HSV (`F1: 0.9000 vs 0.5714`). See [Testing_and_Results.md](Testing_and_Results.md) for full ablations and known limitations.

### Before & After Annotation
| Before (Original Input) | After (ORACLE Annotated Output) |
|---|---|
| ![Original Guardex Input](inputs/guardex_task2_input.jpg) | ![ORACLE Annotated Output](outputs/guardex_task2_oracle.png) |

- **Original Input**: [inputs/guardex_task2_input.jpg](inputs/guardex_task2_input.jpg) (untouched)
- **Annotated Output**: [outputs/guardex_task2_oracle.png](outputs/guardex_task2_oracle.png) ([JSON](outputs/guardex_task2_oracle.json) | [CSV](outputs/guardex_task2_oracle.csv))



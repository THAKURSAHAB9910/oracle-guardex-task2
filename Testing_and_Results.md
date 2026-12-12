# Testing and Results — ORACLE

## 1. Automated Verification (Observed)
Executed `python -m pytest -v` on `Python 3.14.10` (`CPU`):

| Test | Scope | Result |
|---|---|---|
| `tests/test_oracle_synthetic.py::test_pipeline_detects_apples_oranges_and_rejects_unknown` | 900×650 synthetic scene with 5 apples (varied red/red-green), 4 oranges (including 2 touching), 1 blue unknown distractor, 3 exemplars/class | **PASSED** |
| `tests/test_oracle_synthetic.py::test_cli_end_to_end` | End-to-end `run_oracle.py` execution writing PNG, JSON, and CSV outputs | **PASSED** |

**Total**: `2 passed in 4.24s`.

### Observed CLI Benchmark (900×650 Synthetic Scene, CPU)
- **Recognized Fruits**: `9` (`apple: 5`, `orange: 4`)
- **Uncertain / Ambiguous**: `0`
- **Unknown Rejected**: `1` (blue circular distractor rejected below `0.45` threshold)
- **CPU Runtime**: `714.3 ms`
- **Learned Adaptive Feature Weights**:
  - `lab_l_hist`: `0.315`
  - `shape`: `0.198`
  - `lbp_hist`: `0.174`
  - `hsv_hist`: `0.134`
  - `lab_ab_hist`: `0.126`
  - `hog`: `0.053`

---

## 2. Actual Guardex Task 2 Photograph Status
- **Status**: **Pending real photograph**. No Guardex Task 2 photograph was present in the workspace (`d:\task2 v`) at submission time.
- **Compliance**: Per strict evaluation rules, no real-image ground truth, bounding boxes, IoU, precision/recall/F1, or ablation metrics have been fabricated.
- **How to generate real-image results**:
  1. Run `python run_oracle.py --image <guardex_photo.jpg> --output-dir outputs --show`
  2. Inspect `outputs/<stem>_oracle.png` and `outputs/<stem>_oracle.json` for per-instance detections, adaptive weights, and counts.

---

## 3. Known Limitations & Failure Cases
1. **Heavily occluded or tightly clustered fruits**: Power-diagram splitting relies on distinct distance-transform peaks; if one fruit is >50% occluded behind another, only one peak may form.
2. **Backgrounds matching fruit chromaticity**: Wooden tables or orange-red tablecloths can reduce saliency contrast, making exemplar backprojection and edge closure more critical.
3. **Specular highlights / harsh shadows**: Extreme glare on waxy apples can split a single fruit's foreground mask or alter local HSV/Lab histograms.
4. **Exemplar quality**: Adaptive feature weights and color backprojection depend on representative user-selected exemplars (e.g., selecting both red and green apples if both appear in the photo).

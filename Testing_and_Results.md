# Testing and Results — ORACLE

## 1. Real User-Captured Guardex Task 2 Photograph Evaluation (Observed)
- **Input Image**: `inputs/guardex_task2_input.jpg` (`1024 × 768`)
- **Ground Truth (Manual Annotation)**: `10` fruits total — **5 apples** (red-and-yellow striped) and **5 oranges** on a dark mottled granite countertop with overhead light glare, stainless steel cup, patterned towel, and blue container distractors.
- **Exemplars Provided**: 2 apple exemplars and 2 orange exemplars.
- **Outputs Saved**: `outputs/guardex_task2_oracle.png`, `outputs/guardex_task2_oracle.json`, `outputs/guardex_task2_oracle.csv`.

### Detection & Classification Metrics (IoU ≥ 0.50)
| Method | TP | FP | FN | Precision | Recall | F1 | Cls Acc | Mean IoU | Runtime (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ORACLE (Full)** | **9** | **1** | **1** | **0.9000** | **0.9000** | **0.9000** | **1.0000** | **0.7565** | **9370.7 ms** |
| Simple Baseline (single-scale Lab Otsu + mean HSV) | 6 | 5 | 4 | 0.5455 | 0.6000 | 0.5714 | 1.0000 | 0.7390 | 49.4 ms |

- **Instance Counts**: `Apple: 5`, `Orange: 5`, `Total: 10` (`0` duplicate detections).
- **Unknown / Uncertain Handling**: `7` background clutter proposals (stainless cup, towel, granite glare/edges) were rejected as `unknown` (`scores: 0.120 – 0.345`), with `0` background false positives.
- **Learned Adaptive Feature Weights**: `hsv_hist: 0.273`, `lab_ab_hist: 0.229`, `lab_l_hist: 0.176`, `hog: 0.119`, `lbp_hist: 0.104`, `shape: 0.098`.

### Feature Ablation Study (Real User-Captured Photograph)
| Variant | TP | FP | FN | Precision | Recall | F1 | Cls Acc | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ORACLE (Full)** | **9** | **1** | **1** | **0.9000** | **0.9000** | **0.9000** | **1.0000** | **0.7565** |
| No Colour (`hsv_hist`, `lab_ab_hist`, `lab_l_hist` removed) | 3 | 1 | 7 | 0.7500 | 0.3000 | 0.4286 | 1.0000 | 0.7699 |
| No Texture (`lbp_hist`, `hog` removed) | 9 | 2 | 1 | 0.8182 | 0.9000 | 0.8571 | 1.0000 | 0.7565 |
| No Shape (`shape` removed) | 9 | 2 | 1 | 0.8182 | 0.9000 | 0.8571 | 1.0000 | 0.7640 |
| Uniform Weights (adaptive weighting disabled) | 9 | 1 | 1 | 0.9000 | 0.9000 | 0.9000 | 1.0000 | 0.7565 |

*Observations*:
- Removing **colour** collapses recall from `0.9000` to `0.3000` (`F1: 0.9000 -> 0.4286`).
- Removing **texture** or **shape** introduces an extra false positive (`F1: 0.9000 -> 0.8571`).
- ORACLE outperforms the simple baseline by **+0.3286 F1** (`0.9000 vs 0.5714`) by separating touching/clustered fruits and rejecting background clutter.

---

## 2. Automated Verification Suite (`pytest`)
Executed `python -m pytest -v` on `Python 3.14.10` (`CPU`):
- `tests/test_oracle_synthetic.py::test_pipeline_detects_apples_oranges_and_rejects_unknown` — **PASSED**
- `tests/test_oracle_synthetic.py::test_cli_end_to_end` — **PASSED**
- `tests/test_web_app.py::test_web_app_detect_and_record` — **PASSED**

**Total**: `3 passed in 10.04s`.

---

## 3. Known Limitations & Failure Cases
1. **Clustered center-fruit box shift**: In the tight 5-apple cluster, center apple `#10` (`(481, 236, 218, 145)`) had `IoU < 0.50` against its tight ground-truth box (`1 FP, 1 FN` at `IoU >= 0.50`), though all 5 apples and 5 oranges were individually localized and 100% accurately classified.
2. **Specular glare on glossy dark surfaces**: Downweighting `L*` in border saliency prevented the granite glare spot from merging with the bottom-right orange, though heavy glare can still widen nearby proposals.
3. **CPU runtime on dense multi-scale proposals**: ~4–9 s on `1024×768` when many edge/backprojection proposals are generated.

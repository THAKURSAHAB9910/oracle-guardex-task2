# Testing and Results — ORACLE

## 1. Real Guardex Task 2 Photograph Evaluation (Observed)
- **Input Image**: `inputs/guardex_task2_input.jpg` (`1024 × 576`)
- **Ground Truth (Manual Annotation)**: `9` fruits total — **4 apples** (3 red-striped, 1 yellow-green) and **5 oranges** on a wooden cutting board and countertop with ceramic mug, kitchen towel, and tile background distractors.
- **Exemplars Provided**: 2 apple exemplars (1 red-striped + 1 yellow-green) and 2 orange exemplars.
- **Outputs Saved**: `outputs/guardex_task2_oracle.png`, `outputs/guardex_task2_oracle.json`, `outputs/guardex_task2_oracle.csv`.

### Detection & Classification Metrics (IoU ≥ 0.50)
| Method | TP | FP | FN | Precision | Recall | F1 | Cls Acc | Mean IoU | Runtime (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ORACLE (Full)** | **9** | **1** | **0** | **0.9000** | **1.0000** | **0.9474** | **1.0000** | **0.6898** | **1729.6 ms** |
| Simple Baseline (single-scale Lab Otsu + mean HSV) | 0 | 9 | 9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 26.8 ms |

- **Duplicates**: `0` exact duplicate matches on the same ground-truth instance (1 false positive `#12` occurred across the shadow/gap between clustered oranges).
- **Unknown / Uncertain Handling**: `9` background clutter proposals (mug, towel, cabinet edges, and gap regions) were rejected as `unknown` (`scores: 0.125 – 0.331`), with `0` false-positive background classifications.
- **Learned Adaptive Feature Weights**: `hsv_hist: 0.235`, `lab_ab_hist: 0.232`, `lbp_hist: 0.160`, `lab_l_hist: 0.139`, `shape: 0.119`, `hog: 0.115`.

### Feature Ablation Study (Real Guardex Photograph)
| Variant | TP | FP | FN | Precision | Recall | F1 | Cls Acc | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ORACLE (Full)** | **9** | **1** | **0** | **0.9000** | **1.0000** | **0.9474** | **1.0000** | **0.6898** |
| No Colour (`hsv_hist`, `lab_ab_hist`, `lab_l_hist` removed) | 1 | 5 | 8 | 0.1667 | 0.1111 | 0.1333 | 1.0000 | 0.5680 |
| No Texture (`lbp_hist`, `hog` removed) | 6 | 2 | 3 | 0.7500 | 0.6667 | 0.7059 | 1.0000 | 0.6447 |
| No Shape (`shape` removed) | 9 | 1 | 0 | 0.9000 | 1.0000 | 0.9474 | 1.0000 | 0.6898 |
| Uniform Weights (adaptive weighting disabled) | 9 | 1 | 0 | 0.9000 | 1.0000 | 0.9474 | 1.0000 | 0.6898 |

*Observations*:
- Removing **colour** collapses F1 from `0.9474` to `0.1333`.
- Removing **texture** (`lbp_hist`, `hog`) drops recall from `1.0000` to `0.6667` (`F1: 0.9474 -> 0.7059`), confirming that peel texture and gradient structure are critical alongside colour.
- The simple single-scale baseline fails completely (`0/9` at IoU ≥ 0.50) because the wooden cutting board merges with the fruits without center-surround saliency and distance-transform splitting.

---

## 2. Automated Verification Suite (`pytest`)
Executed `python -m pytest -v` on `Python 3.14.10` (`CPU`):
- `tests/test_oracle_synthetic.py::test_pipeline_detects_apples_oranges_and_rejects_unknown` — **PASSED**
- `tests/test_oracle_synthetic.py::test_cli_end_to_end` — **PASSED**
- `tests/test_web_app.py::test_web_app_detect_and_record` — **PASSED**

**Total**: `3 passed in 5.69s`.

---

## 3. Known Limitations & Failure Cases
1. **Inter-fruit shadow/gap false positives in tight clusters**: In the 4-orange cluster, one extra `sal+bp+ws` proposal (`#12`) bridged the shadow/gap between three adjacent oranges (`IoU < 0.35` with each individual orange, so standard pairwise IoU NMS did not suppress it).
2. **Heavily occluded fruits (>50%)**: Power-diagram splitting relies on distinct distance-transform peaks per fruit.
3. **Exemplar representativeness**: Multi-modal appearances (such as both red-striped and yellow-green apples in the Guardex photograph) require at least one exemplar per distinct appearance mode.

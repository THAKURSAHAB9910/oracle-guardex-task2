"""Configuration dataclasses for ORACLE classical CV pipeline."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class OracleConfig:
    """Configuration for ORACLE detection, feature extraction, and open-world gating."""

    # Working resolution (original input image is never modified)
    max_working_dim: int = 960

    # Multi-scale proposal generation
    pyramid_scales: Tuple[float, ...] = (1.0, 0.707, 0.5)
    min_area_ratio: float = 0.0018
    max_area_ratio: float = 0.25
    min_solidity: float = 0.52
    min_circularity: float = 0.20
    min_aspect_ratio: float = 0.38
    max_aspect_ratio: float = 2.60

    # Watershed splitting for touching/overlapping fruits
    watershed_rel_dist_thresh: float = 0.45
    watershed_min_peak_dist: int = 18

    # Fine-stage ROI refinement
    roi_pad_ratio: float = 0.12
    min_fg_fill_ratio: float = 0.22
    max_fg_fill_ratio: float = 0.96

    # Descriptor parameters
    hsv_bins: Tuple[int, int] = (18, 12)
    lab_ab_bins: Tuple[int, int] = (16, 16)
    lab_l_bins: int = 12
    hog_size: int = 64
    lbp_uniform_bins: int = 59

    # Adaptive matching & multi-exemplar aggregation
    top_k_exemplars: int = 3
    nearest_blend: float = 0.92  # preserve multi-modal appearances (e.g. red vs green apples)
    feature_weight_floor: float = 0.05
    feature_weight_ceiling: float = 0.45

    # Open-world rejection & ambiguity gating
    unknown_score_threshold: float = 0.45
    ambiguity_margin: float = 0.07

    # Duplicate suppression & verification
    nms_iou_threshold: float = 0.35
    containment_threshold: float = 0.70
    min_boundary_edge_support: float = 0.03

    # Class names
    classes: Tuple[str, str] = ("apple", "orange")

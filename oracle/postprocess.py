"""Duplicate suppression, instance verification, and open-world rejection/ambiguity gating."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .adaptive_matcher import MatchEvidence
from .config import OracleConfig
from .proposals import CandidateRegion


@dataclass
class ScoredCandidate:
    """Candidate region paired with its adaptive match evidence and final decision."""

    region: CandidateRegion
    evidence: MatchEvidence
    label: str  # "apple", "orange", "ambiguous", or "unknown"
    confidence: float
    is_uncertain: bool


def _box_iou_and_containment(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> Tuple[float, float, float]:
    """Return (iou, overlap_over_a, overlap_over_b)."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0, 0.0, 0.0
    area_a = max(aw * ah, 1)
    area_b = max(bw * bh, 1)
    iou = inter / float(area_a + area_b - inter)
    return iou, inter / float(area_a), inter / float(area_b)


def classify_and_gate(
    region: CandidateRegion,
    evidence: MatchEvidence,
    config: OracleConfig,
) -> Optional[ScoredCandidate]:
    """Apply instance-level verification and open-world unknown/ambiguous gating."""
    # Instance-level boundary verification
    if region.boundary_edge_support < config.min_boundary_edge_support:
        return None

    best_score = evidence.best_score
    margin = evidence.margin

    if best_score < config.unknown_score_threshold:
        label = "unknown"
        is_uncertain = True
    elif margin < config.ambiguity_margin:
        label = "ambiguous"
        is_uncertain = True
    else:
        label = evidence.best_class
        is_uncertain = False

    return ScoredCandidate(
        region=region,
        evidence=evidence,
        label=label,
        confidence=best_score,
        is_uncertain=is_uncertain,
    )


def _union_coverage_ratio(
    cand_box: Tuple[int, int, int, int],
    kept_boxes: List[Tuple[int, int, int, int]],
) -> float:
    """Fraction of cand_box area already covered by the union of kept_boxes."""
    cx, cy, cw, ch = cand_box
    if cw <= 0 or ch <= 0 or not kept_boxes:
        return 0.0
    mask = np.zeros((ch, cw), dtype=np.uint8)
    for kx, ky, kw, kh in kept_boxes:
        ix1 = max(0, kx - cx)
        iy1 = max(0, ky - cy)
        ix2 = min(cw, (kx + kw) - cx)
        iy2 = min(ch, (ky + kh) - cy)
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = 1
    return float(mask.sum()) / float(cw * ch)


def suppress_duplicates(
    scored: List[ScoredCandidate],
    config: Optional[OracleConfig] = None,
) -> List[ScoredCandidate]:
    """Class-agnostic IoU NMS, containment, and multi-box union coverage suppression."""
    if config is None:
        config = OracleConfig()
    if not scored:
        return []

    # Prioritize recognized fruits over unknown/ambiguous, then higher score
    def sort_key(item: ScoredCandidate) -> Tuple[int, float]:
        tier = 0 if item.label == "unknown" else (1 if item.label == "ambiguous" else 2)
        return (tier, item.confidence)

    ordered = sorted(scored, key=sort_key, reverse=True)
    kept: List[ScoredCandidate] = []

    for cand in ordered:
        duplicate = False
        for k in kept:
            iou, ov_cand, ov_kept = _box_iou_and_containment(cand.region.bbox, k.region.bbox)
            if iou >= config.nms_iou_threshold:
                duplicate = True
                break
            # Suppress inner highlight/stem sub-boxes contained within a larger fruit
            if ov_cand >= config.containment_threshold or ov_kept >= config.containment_threshold:
                duplicate = True
                break
        if not duplicate and kept:
            # Suppress bridge/gap proposals mostly covered by already-kept adjacent objects
            cov = _union_coverage_ratio(cand.region.bbox, [k.region.bbox for k in kept])
            if cov >= 0.65:
                duplicate = True
        if not duplicate:
            kept.append(cand)

    return kept

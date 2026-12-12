"""End-to-end ORACLE pipeline orchestrator and structured JSON/CSV exporters."""

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .adaptive_matcher import AdaptiveEvidenceMatcher
from .config import OracleConfig
from .descriptors import extract_fingerprint
from .exemplars import Exemplar
from .postprocess import ScoredCandidate, classify_and_gate, suppress_duplicates
from .proposals import generate_proposals


@dataclass
class Detection:
    """Public serializable detection record."""

    id: int
    label: str
    score: float
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    class_scores: Dict[str, float]
    margin: float
    is_uncertain: bool
    feature_similarities: Dict[str, Dict[str, float]]
    proposal_source: str
    boundary_edge_support: float

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "score": round(self.score, 4),
            "bbox": {
                "x": int(self.bbox[0]),
                "y": int(self.bbox[1]),
                "w": int(self.bbox[2]),
                "h": int(self.bbox[3]),
            },
            "class_scores": {k: round(v, 4) for k, v in self.class_scores.items()},
            "margin": round(self.margin, 4),
            "is_uncertain": self.is_uncertain,
            "feature_similarities": {
                cls: {fk: round(fv, 4) for fk, fv in fdict.items()}
                for cls, fdict in self.feature_similarities.items()
            },
            "proposal_source": self.proposal_source,
            "boundary_edge_support": round(self.boundary_edge_support, 4),
        }


@dataclass
class OracleResult:
    """Complete ORACLE run result with counts, adaptive weights, and detections."""

    image_shape: Tuple[int, int, int]
    detections: List[Detection]
    class_counts: Dict[str, int]
    total_recognized_fruits: int
    ambiguous_count: int
    unknown_count: int
    feature_weights: Dict[str, float]
    elapsed_ms: float

    def to_dict(self) -> dict:
        return {
            "image_shape": {
                "height": int(self.image_shape[0]),
                "width": int(self.image_shape[1]),
                "channels": int(self.image_shape[2]),
            },
            "summary": {
                "class_counts": self.class_counts,
                "total_recognized_fruits": self.total_recognized_fruits,
                "ambiguous_count": self.ambiguous_count,
                "unknown_count": self.unknown_count,
                "total_candidates_kept": len(self.detections),
                "elapsed_ms": round(self.elapsed_ms, 2),
            },
            "adaptive_feature_weights": {k: round(v, 4) for k, v in self.feature_weights.items()},
            "detections": [d.to_dict() for d in self.detections],
        }

    def save_json(self, path: str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def save_csv(self, path: str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "id", "label", "score", "x", "y", "w", "h",
            "apple_score", "orange_score", "margin", "is_uncertain",
            "proposal_source", "boundary_edge_support",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for d in self.detections:
                writer.writerow({
                    "id": d.id,
                    "label": d.label,
                    "score": round(d.score, 4),
                    "x": d.bbox[0],
                    "y": d.bbox[1],
                    "w": d.bbox[2],
                    "h": d.bbox[3],
                    "apple_score": round(d.class_scores.get("apple", 0.0), 4),
                    "orange_score": round(d.class_scores.get("orange", 0.0), 4),
                    "margin": round(d.margin, 4),
                    "is_uncertain": d.is_uncertain,
                    "proposal_source": d.proposal_source,
                    "boundary_edge_support": round(d.boundary_edge_support, 4),
                })


class OraclePipeline:
    """Classical CV pipeline for adaptive multi-exemplar fruit detection & open-world gating."""

    def __init__(self, exemplars: Dict[str, List[Exemplar]], config: Optional[OracleConfig] = None):
        self.config = config or OracleConfig()
        self.exemplars = exemplars
        self.matcher = AdaptiveEvidenceMatcher(exemplars, self.config)

    def detect(self, image_bgr: np.ndarray) -> OracleResult:
        """Run detection on an arbitrary BGR photograph without modifying the input array."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or could not be decoded.")

        t0 = time.perf_counter()
        # Coarse-to-fine candidate proposals
        regions = generate_proposals(image_bgr, exemplars=self.exemplars, config=self.config)

        scored: List[ScoredCandidate] = []
        for reg in regions:
            x, y, w, h = reg.bbox
            roi_bgr = image_bgr[y : y + h, x : x + w]
            if roi_bgr.size == 0:
                continue
            fp = extract_fingerprint(roi_bgr, reg.mask, reg.contour, config=self.config)
            ev = self.matcher.score_candidate(fp)
            gated = classify_and_gate(reg, ev, self.config)
            if gated is not None:
                scored.append(gated)

        final_cands = suppress_duplicates(scored, self.config)
        # Sort top-to-bottom, left-to-right for deterministic IDs
        final_cands.sort(key=lambda c: (c.region.bbox[1] // 40, c.region.bbox[0]))

        detections: List[Detection] = []
        class_counts: Dict[str, int] = {cls: 0 for cls in self.exemplars.keys()}
        ambiguous_count = 0
        unknown_count = 0

        for idx, cand in enumerate(final_cands, start=1):
            if cand.label in class_counts:
                class_counts[cand.label] += 1
            elif cand.label == "ambiguous":
                ambiguous_count += 1
            else:
                unknown_count += 1

            detections.append(
                Detection(
                    id=idx,
                    label=cand.label,
                    score=cand.confidence,
                    bbox=cand.region.bbox,
                    class_scores=cand.evidence.class_scores,
                    margin=cand.evidence.margin,
                    is_uncertain=cand.is_uncertain,
                    feature_similarities=cand.evidence.feature_similarities,
                    proposal_source=cand.region.proposal_source,
                    boundary_edge_support=cand.region.boundary_edge_support,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return OracleResult(
            image_shape=image_bgr.shape,
            detections=detections,
            class_counts=class_counts,
            total_recognized_fruits=sum(class_counts.values()),
            ambiguous_count=ambiguous_count,
            unknown_count=unknown_count,
            feature_weights=self.matcher.feature_weights,
            elapsed_ms=elapsed_ms,
        )

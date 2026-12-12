"""Adaptive classical descriptor weighting and multi-exemplar evidence matching."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .config import OracleConfig
from .descriptors import VisualFingerprint
from .exemplars import Exemplar


FEATURE_KEYS = ("hsv_hist", "lab_ab_hist", "lab_l_hist", "lbp_hist", "hog", "shape")
HIST_KEYS = {"hsv_hist", "lab_ab_hist", "lab_l_hist", "lbp_hist"}


def compute_feature_distance(fp_a: VisualFingerprint, fp_b: VisualFingerprint, key: str) -> float:
    """Compute bounded classical distance in [0, 1] for a specific descriptor key."""
    a = getattr(fp_a, key)
    b = getattr(fp_b, key)

    if key in HIST_KEYS:
        d = cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)
        return float(np.clip(d, 0.0, 1.0))
    if key == "hog":
        cos_sim = float(np.dot(a, b))
        return float(np.clip((1.0 - cos_sim) * 0.5, 0.0, 1.0))
    if key == "shape":
        l2 = float(np.linalg.norm(a - b)) / np.sqrt(max(len(a), 1))
        return float(np.tanh(l2 * 1.2))
    raise ValueError(f"Unknown feature key: {key}")


@dataclass
class MatchEvidence:
    """Transparent per-candidate scoring breakdown against all classes."""

    class_scores: Dict[str, float]
    best_class: str
    best_score: float
    second_score: float
    margin: float
    feature_similarities: Dict[str, Dict[str, float]]
    nearest_exemplar_source: Dict[str, str]


class AdaptiveEvidenceMatcher:
    """Learns adaptive feature weights from user exemplars and scores candidates transparently."""

    def __init__(self, exemplars: Dict[str, List[Exemplar]], config: Optional[OracleConfig] = None):
        self.config = config or OracleConfig()
        self.exemplars = exemplars
        self.classes = list(exemplars.keys())
        if len(self.classes) < 2:
            raise ValueError("AdaptiveEvidenceMatcher requires at least 2 classes of exemplars.")

        self.feature_weights: Dict[str, float] = {}
        self.feature_gammas: Dict[str, float] = {}
        self._fit_adaptive_weights()

    def _fit_adaptive_weights(self) -> None:
        """Compute Fisher-like class discrimination & intra-class reliability weights from exemplars."""
        raw_weights: Dict[str, float] = {}

        for key in FEATURE_KEYS:
            within_dists: List[float] = []
            for cls in self.classes:
                items = self.exemplars[cls]
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        within_dists.append(
                            compute_feature_distance(items[i].fingerprint, items[j].fingerprint, key)
                        )

            between_dists: List[float] = []
            for i in range(len(self.classes)):
                for j in range(i + 1, len(self.classes)):
                    for ex_a in self.exemplars[self.classes[i]]:
                        for ex_b in self.exemplars[self.classes[j]]:
                            between_dists.append(
                                compute_feature_distance(ex_a.fingerprint, ex_b.fingerprint, key)
                            )

            d_within = float(np.mean(within_dists)) if within_dists else 0.15
            std_within = float(np.std(within_dists)) if within_dists else 0.05
            d_between = float(np.mean(between_dists)) if between_dists else 0.40

            discrimination = d_between / (d_within + 0.12)
            reliability = 1.0 / (1.0 + std_within)
            raw_weights[key] = discrimination * reliability

            # Scale sensitivity parameter gamma from exemplar separation (capped to avoid harsh penalties)
            self.feature_gammas[key] = float(np.clip(1.6 / max(d_between, 0.35), 1.5, 3.2))

        # Normalize with floor/ceiling bounds so no single cue dominates blindly
        total = sum(raw_weights.values()) or 1.0
        bounded = {
            k: float(np.clip(v / total, self.config.feature_weight_floor, self.config.feature_weight_ceiling))
            for k, v in raw_weights.items()
        }
        b_total = sum(bounded.values()) or 1.0
        self.feature_weights = {k: v / b_total for k, v in bounded.items()}

    def score_candidate(self, fp: VisualFingerprint) -> MatchEvidence:
        """Compare candidate fingerprint against all exemplars and return transparent evidence."""
        class_scores: Dict[str, float] = {}
        feature_sims: Dict[str, Dict[str, float]] = {}
        nearest_sources: Dict[str, str] = {}

        for cls in self.classes:
            items = self.exemplars[cls]
            per_feat_sim: Dict[str, float] = {}
            total_ex_dists = np.zeros(len(items), dtype=np.float32)

            for key in FEATURE_KEYS:
                dists = [compute_feature_distance(fp, ex.fingerprint, key) for ex in items]
                d_sorted = sorted(dists)
                k = min(self.config.top_k_exemplars, len(d_sorted))
                d_agg = (
                    self.config.nearest_blend * d_sorted[0]
                    + (1.0 - self.config.nearest_blend) * float(np.mean(d_sorted[:k]))
                )
                sim = float(np.exp(-self.feature_gammas[key] * d_agg))
                per_feat_sim[key] = sim
                total_ex_dists += self.feature_weights[key] * np.array(dists, dtype=np.float32)

            arith_score = float(sum(self.feature_weights[k] * per_feat_sim[k] for k in FEATURE_KEYS))
            # Weighted geometric mean penalizes severe mismatches on high-weight cues (open-world rejection)
            log_geom = sum(
                self.feature_weights[k] * float(np.log(max(per_feat_sim[k], 0.02)))
                for k in FEATURE_KEYS
            )
            geom_score = float(np.exp(log_geom))
            raw_score = 0.50 * arith_score + 0.50 * geom_score
            # Soft veto if any important cue (weight >= 0.10) has a severe mismatch
            key_cues = [k for k, w in self.feature_weights.items() if w >= 0.10] or list(FEATURE_KEYS)
            min_key_sim = min(per_feat_sim[k] for k in key_cues)
            veto_factor = 0.20 + 0.80 * min(1.0, min_key_sim / 0.28)
            class_scores[cls] = raw_score * veto_factor
            feature_sims[cls] = per_feat_sim
            best_ex_idx = int(np.argmin(total_ex_dists))
            nearest_sources[cls] = items[best_ex_idx].source

        ranked = sorted(class_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_class, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0

        return MatchEvidence(
            class_scores=class_scores,
            best_class=best_class,
            best_score=best_score,
            second_score=second_score,
            margin=best_score - second_score,
            feature_similarities=feature_sims,
            nearest_exemplar_source=nearest_sources,
        )

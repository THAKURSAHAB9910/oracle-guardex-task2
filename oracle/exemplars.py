"""Exemplar management: interactive OpenCV ROI selection and reference crop loading."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .config import OracleConfig
from .descriptors import VisualFingerprint, extract_fingerprint


@dataclass
class Exemplar:
    """Single labeled reference exemplar."""

    label: str
    crop_bgr: np.ndarray
    mask: np.ndarray
    fingerprint: VisualFingerprint
    source: str = "interactive"
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) if from image


def segment_exemplar_foreground(crop_bgr: np.ndarray) -> np.ndarray:
    """Estimate foreground fruit mask inside an exemplar crop using classical center-biased Otsu/edges."""
    h, w = crop_bgr.shape[:2]
    if h < 8 or w < 8:
        return np.full((h, w), 255, dtype=np.uint8)

    # Estimate border background color from 10% outer frame
    border = max(2, min(h, w) // 10)
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border, :] = True
    border_mask[-border:, :] = True
    border_mask[:, :border] = True
    border_mask[:, -border:] = True

    bg_med = np.median(lab[border_mask], axis=0)
    dist_map = np.linalg.norm(lab - bg_med, axis=2)
    dist_u8 = cv2.normalize(dist_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, fg_mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Clean up with morphology and keep largest central component
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    fg_ratio = cv2.countNonZero(fg_mask) / float(h * w)
    if fg_ratio < 0.15 or fg_ratio > 0.95:
        # Fallback to elliptical center mask (tight crop around fruit)
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            fg_mask,
            (w // 2, h // 2),
            (max(1, int(w * 0.42)), max(1, int(h * 0.42))),
            0, 0, 360, 255, -1,
        )
    return fg_mask


def load_exemplars_from_dir(
    crop_dirs: Dict[str, str],
    config: Optional[OracleConfig] = None,
) -> Dict[str, List[Exemplar]]:
    """Load reference crop images from class -> directory path mapping."""
    if config is None:
        config = OracleConfig()

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    bank: Dict[str, List[Exemplar]] = {}

    for label, dir_path in crop_dirs.items():
        p = Path(dir_path)
        if not p.exists() or not p.is_dir():
            raise FileNotFoundError(f"Exemplar directory for '{label}' not found: {dir_path}")

        items: List[Exemplar] = []
        for img_path in sorted(p.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            crop = cv2.imread(str(img_path))
            if crop is None or crop.size == 0:
                continue
            mask = segment_exemplar_foreground(crop)
            fp = extract_fingerprint(crop, mask, config=config)
            items.append(
                Exemplar(
                    label=label,
                    crop_bgr=crop,
                    mask=mask,
                    fingerprint=fp,
                    source=str(img_path),
                )
            )
        if not items:
            raise ValueError(f"No valid image crops found for '{label}' in {dir_path}")
        bank[label] = items

    return bank


def select_exemplars_interactive(
    image_bgr: np.ndarray,
    classes: Tuple[str, ...] = ("apple", "orange"),
    config: Optional[OracleConfig] = None,
) -> Dict[str, List[Exemplar]]:
    """Let user interactively draw multiple bounding boxes per class on the input photo."""
    if config is None:
        config = OracleConfig()

    h, w = image_bgr.shape[:2]
    # Scale down for display if image is huge, while mapping boxes back to original
    max_disp = 1100
    scale = min(1.0, max_disp / float(max(h, w)))
    disp = cv2.resize(image_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else image_bgr.copy()

    bank: Dict[str, List[Exemplar]] = {}
    for label in classes:
        win_name = f"ORACLE - Select {label.upper()} exemplars (SPACE/ENTER to add, ESC/C when done)"
        rois = cv2.selectROIs(win_name, disp, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(win_name)

        items: List[Exemplar] = []
        if rois is not None and len(rois) > 0:
            for (rx, ry, rw, rh) in rois:
                if rw < 8 or rh < 8:
                    continue
                ox = max(0, int(round(rx / scale)))
                oy = max(0, int(round(ry / scale)))
                ow = min(w - ox, int(round(rw / scale)))
                oh = min(h - oy, int(round(rh / scale)))
                if ow < 8 or oh < 8:
                    continue
                crop = image_bgr[oy : oy + oh, ox : ox + ow].copy()
                mask = segment_exemplar_foreground(crop)
                fp = extract_fingerprint(crop, mask, config=config)
                items.append(
                    Exemplar(
                        label=label,
                        crop_bgr=crop,
                        mask=mask,
                        fingerprint=fp,
                        source="interactive",
                        bbox=(ox, oy, ow, oh),
                    )
                )
        if not items:
            raise ValueError(f"No exemplars selected for class '{label}'. At least 1 is required.")
        bank[label] = items

    return bank

"""Classical visual fingerprint extraction: HSV/Lab, Uniform LBP, HOG, and Hu/shape."""

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from .config import OracleConfig


def _build_uniform_lbp_lut() -> np.ndarray:
    """Build 256-entry lookup table for 8-neighbor rotation-invariant/uniform LBP (59 bins)."""
    lut = np.full(256, 58, dtype=np.int32)
    uniform_idx = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[code] = uniform_idx
            uniform_idx += 1
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()


def compute_hog(gray_patch: np.ndarray, cell_size: int = 8, nbins: int = 9) -> np.ndarray:
    """Compute vectorized HOG descriptor (8x8 cells, 2x2 cell block L2 normalization)."""
    gx = cv2.Sobel(gray_patch, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray_patch, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    h, w = gray_patch.shape[:2]
    cy, cx = h // cell_size, w // cell_size
    mag = mag[: cy * cell_size, : cx * cell_size]
    ang = ang[: cy * cell_size, : cx * cell_size]

    bin_width = 180.0 / nbins
    bin_idx = np.clip((ang / bin_width).astype(np.int32), 0, nbins - 1)

    cells = np.zeros((cy, cx, nbins), dtype=np.float32)
    for b in range(nbins):
        b_mag = np.where(bin_idx == b, mag, 0.0)
        b_mag_blocks = b_mag.reshape(cy, cell_size, cx, cell_size)
        cells[:, :, b] = b_mag_blocks.sum(axis=(1, 3))

    # 2x2 cell block L2-Hys normalization with stride 1
    blocks = []
    for y in range(cy - 1):
        for x in range(cx - 1):
            blk = cells[y : y + 2, x : x + 2, :].ravel()
            norm = float(np.sqrt(np.sum(blk * blk) + 1e-6))
            blk = np.clip(blk / norm, 0.0, 0.2)
            norm2 = float(np.sqrt(np.sum(blk * blk) + 1e-6))
            blocks.append(blk / norm2)

    if not blocks:
        return _safe_l2_normalize(cells.ravel())
    return _safe_l2_normalize(np.concatenate(blocks))


@dataclass
class VisualFingerprint:
    """Multi-cue classical visual descriptor for a candidate or exemplar."""

    hsv_hist: np.ndarray
    lab_ab_hist: np.ndarray
    lab_l_hist: np.ndarray
    lbp_hist: np.ndarray
    hog: np.ndarray
    shape: np.ndarray

    def as_dict(self) -> dict:
        return {
            "hsv_hist": self.hsv_hist,
            "lab_ab_hist": self.lab_ab_hist,
            "lab_l_hist": self.lab_l_hist,
            "lbp_hist": self.lbp_hist,
            "hog": self.hog,
            "shape": self.shape,
        }


def _safe_l1_normalize(vec: np.ndarray) -> np.ndarray:
    vec = vec.astype(np.float32, copy=False).ravel()
    total = float(vec.sum())
    if total > 1e-8:
        return vec / total
    return np.full_like(vec, 1.0 / max(len(vec), 1), dtype=np.float32)


def _safe_l2_normalize(vec: np.ndarray) -> np.ndarray:
    vec = vec.astype(np.float32, copy=False).ravel()
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        return vec / norm
    return vec


def compute_uniform_lbp_hist(gray: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute vectorized 59-bin uniform LBP histogram inside mask."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return np.full(59, 1.0 / 59.0, dtype=np.float32)

    center = gray[1:-1, 1:-1]
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1), (1, 1), (1, 0),
        (1, -1), (0, -1),
    ]
    h, w = center.shape
    code = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        y0, y1 = 1 + dy, 1 + dy + h
        x0, x1 = 1 + dx, 1 + dx + w
        neighbor = gray[y0:y1, x0:x1]
        code |= ((neighbor >= center).astype(np.uint8) << bit)

    mapped = _UNIFORM_LBP_LUT[code]
    if mask is not None:
        valid = mask[1:-1, 1:-1] > 0
        if np.any(valid):
            hist = np.bincount(mapped[valid], minlength=59).astype(np.float32)
        else:
            hist = np.bincount(mapped.ravel(), minlength=59).astype(np.float32)
    else:
        hist = np.bincount(mapped.ravel(), minlength=59).astype(np.float32)
    return _safe_l1_normalize(hist)


def compute_shape_vector(mask: np.ndarray, contour: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute 7 signed log-Hu moments + circularity, solidity, extent."""
    bin_mask = (mask > 0).astype(np.uint8)
    if contour is None:
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return np.zeros(10, dtype=np.float32)
        contour = max(contours, key=cv2.contourArea)

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    _, _, bw, bh = cv2.boundingRect(contour)
    box_area = float(max(bw * bh, 1))

    circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 1e-5 else 0.0
    solidity = (area / hull_area) if hull_area > 1e-5 else 0.0
    extent = area / box_area

    moments = cv2.moments(bin_mask)
    hu = cv2.HuMoments(moments).ravel()[:4]
    # Use log10(|hu|) on first 4 rotation/scale-invariant moments (avoids sign-flip instability near 0)
    hu_log = np.clip(-np.log10(np.abs(hu) + 1e-8), 0.0, 8.0) / 8.0

    vec = np.concatenate([
        hu_log.astype(np.float32),
        np.array([circularity, solidity, extent], dtype=np.float32),
    ])
    return vec


def extract_fingerprint(
    bgr_roi: np.ndarray,
    mask_roi: Optional[np.ndarray] = None,
    contour: Optional[np.ndarray] = None,
    config: Optional[OracleConfig] = None,
) -> VisualFingerprint:
    """Extract multi-cue classical visual fingerprint from a BGR ROI and optional foreground mask."""
    if config is None:
        config = OracleConfig()

    if bgr_roi is None or bgr_roi.size == 0:
        raise ValueError("Empty ROI passed to extract_fingerprint.")

    h, w = bgr_roi.shape[:2]
    if mask_roi is None:
        mask = np.full((h, w), 255, dtype=np.uint8)
    else:
        mask = (mask_roi > 0).astype(np.uint8) * 255
        if cv2.countNonZero(mask) < 9:
            mask = np.full((h, w), 255, dtype=np.uint8)

    # Color spaces
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)

    # 1. HSV 2D histogram (Hue + Saturation)
    hsv_hist = cv2.calcHist(
        [hsv], [0, 1], mask,
        [config.hsv_bins[0], config.hsv_bins[1]],
        [0, 180, 0, 256],
    )
    hsv_hist = _safe_l1_normalize(hsv_hist)

    # 2. Lab 2D (a*, b*) histogram (chromaticity, less sensitive to brightness)
    lab_ab_hist = cv2.calcHist(
        [lab], [1, 2], mask,
        [config.lab_ab_bins[0], config.lab_ab_bins[1]],
        [0, 256, 0, 256],
    )
    lab_ab_hist = _safe_l1_normalize(lab_ab_hist)

    # 3. Illumination-normalized Lab L* histogram (robust to global exposure shifts)
    l_chan = lab[:, :, 0]
    fg_vals = l_chan[mask > 0]
    if fg_vals.size > 16 and (fg_vals.max() - fg_vals.min()) > 4:
        l_norm = np.clip(
            (l_chan.astype(np.float32) - float(fg_vals.min()))
            * (255.0 / float(fg_vals.max() - fg_vals.min())),
            0, 255,
        ).astype(np.uint8)
    else:
        l_norm = l_chan
    lab_l_hist = cv2.calcHist([l_norm], [0], mask, [config.lab_l_bins], [0, 256])
    lab_l_hist = _safe_l1_normalize(lab_l_hist)

    # 4. Uniform LBP on canonical resized patch (scale-consistent peel texture)
    patch_sz = config.hog_size
    gray_resized = cv2.resize(gray, (patch_sz, patch_sz), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(mask, (patch_sz, patch_sz), interpolation=cv2.INTER_NEAREST)
    lbp_hist = compute_uniform_lbp_hist(gray_resized, mask_resized)

    # 5. HOG on masked & contrast-normalized canonical patch
    masked_gray = cv2.bitwise_and(gray_resized, gray_resized, mask=mask_resized)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    hog_input = clahe.apply(masked_gray)
    hog_vec = compute_hog(hog_input, cell_size=8, nbins=9)

    # 6. Shape & Hu moments
    shape_vec = compute_shape_vector(mask, contour)

    return VisualFingerprint(
        hsv_hist=hsv_hist,
        lab_ab_hist=lab_ab_hist,
        lab_l_hist=lab_l_hist,
        lbp_hist=lbp_hist,
        hog=hog_vec,
        shape=shape_vec,
    )

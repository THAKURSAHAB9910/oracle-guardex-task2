"""Coarse-to-fine classical candidate region proposal & watershed instance splitting."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from .config import OracleConfig
from .exemplars import Exemplar


@dataclass
class CandidateRegion:
    """Refined candidate fruit region in original image coordinates."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in original image
    mask: np.ndarray                 # foreground mask within bbox (uint8, 0/255)
    contour: np.ndarray              # contour in bbox-local coordinates
    proposal_source: str             # cue origin for transparency
    boundary_edge_support: float     # fraction of contour perimeter with strong edge


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    med = float(np.median(gray))
    low = int(max(10, (1.0 - sigma) * med))
    high = int(min(255, (1.0 + sigma) * med))
    if high <= low:
        high = min(255, low + 40)
    return cv2.Canny(gray, low, high)


def _compute_saliency_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Color-agnostic foreground mask combining center-surround & border Lab contrast."""
    h, w = img_bgr.shape[:2]
    lab = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    lab = cv2.cvtColor(lab, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Center-surround local contrast (robust on textured/multi-region backgrounds like wood + tiles)
    k = max(31, (min(h, w) // 4) | 1)
    surr = cv2.GaussianBlur(lab, (k, k), 0)
    local_dist = np.linalg.norm(lab[:, :, 1:] - surr[:, :, 1:], axis=2)

    # Border background distance (effective on uniform backgrounds)
    b = max(4, min(h, w) // 18)
    border_pixels = np.concatenate([
        lab[:b, :, :].reshape(-1, 3),
        lab[-b:, :, :].reshape(-1, 3),
        lab[:, :b, :].reshape(-1, 3),
        lab[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border_pixels, axis=0)
    bg_mad = np.median(np.abs(border_pixels - bg_med), axis=0) + 6.0
    # Downweight L* so glossy glare/shadows on dark/bright surfaces do not merge into objects
    scale_lab = np.array([0.35, 1.0, 1.0], dtype=np.float32)
    border_dist = np.sqrt(np.sum((((lab - bg_med) * scale_lab) / bg_mad) ** 2, axis=2))

    # Normalize and combine both cues
    local_u8 = cv2.normalize(local_dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32)
    border_u8 = cv2.normalize(border_dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32)
    comb_u8 = np.clip(0.55 * local_u8 + 0.45 * border_u8, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(comb_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def _compute_exemplar_backproj_mask(
    img_bgr: np.ndarray,
    exemplars: Optional[Dict[str, List[Exemplar]]],
) -> Optional[np.ndarray]:
    """Exemplar-guided HSV+Lab backprojection mask to boost fruit regions on busy backgrounds."""
    if not exemplars:
        return None

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    combined = np.zeros(img_bgr.shape[:2], dtype=np.float32)

    for items in exemplars.values():
        for ex in items:
            ex_hsv = cv2.cvtColor(ex.crop_bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([ex_hsv], [0, 1], ex.mask, [18, 12], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
            bp = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1.0)
            combined = np.maximum(combined, bp.astype(np.float32))

    combined = cv2.GaussianBlur(combined, (9, 9), 0)
    comb_u8 = np.clip(combined, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(comb_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    return mask


def _watershed_split(bin_mask: np.ndarray, config: OracleConfig) -> List[np.ndarray]:
    """Split touching/overlapping objects via distance-transform peaks + power-diagram partitioning."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=1)

    if cv2.countNonZero(clean) < 32:
        return []

    num_comp, comp_labels = cv2.connectedComponents(clean)
    instance_masks: List[np.ndarray] = []

    for cid in range(1, num_comp):
        comp = (comp_labels == cid).astype(np.uint8) * 255
        if cv2.countNonZero(comp) < 32:
            continue

        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        max_val = float(dist.max())
        if max_val < 4.0:
            continue

        win = max(config.watershed_min_peak_dist | 1, int(min(bin_mask.shape[:2]) * 0.055) | 1)
        local_max = (dist == maximum_filter(dist, size=win))
        thresh = config.watershed_rel_dist_thresh * max_val
        peaks = (local_max & (dist >= thresh)).astype(np.uint8)

        # Merge adjacent plateau pixels belonging to the same peak
        peaks_dil = cv2.dilate(peaks, np.ones((5, 5), dtype=np.uint8), iterations=1)
        num_peaks, peak_labels = cv2.connectedComponents(peaks_dil)
        if num_peaks <= 2:
            # Single peak -> no split needed
            instance_masks.append(comp)
            continue

        # Extract representative (y, x, radius) for each distinct peak
        centers = []
        for pid in range(1, num_peaks):
            ys, xs = np.where((peak_labels == pid) & (peaks > 0))
            if ys.size == 0:
                continue
            py = float(np.mean(ys))
            px = float(np.mean(xs))
            pr = float(np.max(dist[ys, xs]))
            centers.append((py, px, pr))

        if len(centers) <= 1:
            instance_masks.append(comp)
            continue

        # Power-diagram partitioning: argmin_k (||p - c_k||^2 - r_k^2) splits at exact neck
        fg_ys, fg_xs = np.where(comp > 0)
        power_dists = np.stack(
            [(fg_ys - cy) ** 2 + (fg_xs - cx) ** 2 - (cr ** 2) for (cy, cx, cr) in centers],
            axis=0,
        )
        owners = np.argmin(power_dists, axis=0)

        for k in range(len(centers)):
            sel = owners == k
            if np.count_nonzero(sel) < 24:
                continue
            inst = np.zeros_like(comp)
            inst[fg_ys[sel], fg_xs[sel]] = 255
            instance_masks.append(inst)

    return instance_masks


def _is_geometrically_plausible(
    contour: np.ndarray,
    img_area: float,
    config: OracleConfig,
) -> bool:
    area = float(cv2.contourArea(contour))
    if area < config.min_area_ratio * img_area or area > config.max_area_ratio * img_area:
        return False

    _, _, bw, bh = cv2.boundingRect(contour)
    if bw < 10 or bh < 10:
        return False
    aspect = bw / float(bh)
    if aspect < config.min_aspect_ratio or aspect > config.max_aspect_ratio:
        return False

    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 1e-5 else 0.0
    if solidity < config.min_solidity:
        return False

    perim = float(cv2.arcLength(contour, True))
    circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-5 else 0.0
    if circularity < config.min_circularity:
        return False

    return True


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(max(union, 1))


def _dedup_coarse_boxes(
    boxes_with_src: List[Tuple[Tuple[int, int, int, int], str, Optional[np.ndarray]]],
    iou_thresh: float = 0.65,
) -> List[Tuple[Tuple[int, int, int, int], str, Optional[np.ndarray]]]:
    kept: List[Tuple[Tuple[int, int, int, int], str, Optional[np.ndarray]]] = []
    for box, src, mask in boxes_with_src:
        if all(_iou(box, kbox) < iou_thresh for kbox, _, _ in kept):
            kept.append((box, src, mask))
    return kept


def generate_proposals(
    image_bgr: np.ndarray,
    exemplars: Optional[Dict[str, List[Exemplar]]] = None,
    config: Optional[OracleConfig] = None,
) -> List[CandidateRegion]:
    """Generate refined candidate regions across arbitrary input photographs."""
    if config is None:
        config = OracleConfig()

    orig_h, orig_w = image_bgr.shape[:2]
    work_scale = min(1.0, config.max_working_dim / float(max(orig_h, orig_w)))
    if work_scale < 1.0:
        work_w = max(32, int(round(orig_w * work_scale)))
        work_h = max(32, int(round(orig_h * work_scale)))
        work_img = cv2.resize(image_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_img = image_bgr
        work_h, work_w = orig_h, orig_w

    coarse_boxes: List[Tuple[Tuple[int, int, int, int], str, Optional[np.ndarray]]] = []

    # Coarse multi-scale pyramid pass
    for pyr_scale in config.pyramid_scales:
        if pyr_scale < 1.0:
            pw = max(32, int(round(work_w * pyr_scale)))
            ph = max(32, int(round(work_h * pyr_scale)))
            scaled = cv2.resize(work_img, (pw, ph), interpolation=cv2.INTER_AREA)
        else:
            scaled = work_img
            ph, pw = work_h, work_w

        img_area = float(pw * ph)
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)

        # Cue 1: Color-agnostic Lab saliency
        sal_mask = _compute_saliency_mask(scaled)

        # Cue 2: Exemplar-guided backprojection
        bp_mask = _compute_exemplar_backproj_mask(scaled, exemplars)

        # Cue 3: Edge-closed foreground regions
        edges = _auto_canny(cv2.GaussianBlur(gray, (5, 5), 0))
        edge_closed = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )

        cue_masks: List[Tuple[np.ndarray, str]] = [(sal_mask, "saliency")]
        if bp_mask is not None:
            cue_masks.append((bp_mask, "backproj"))
            cue_masks.append((cv2.bitwise_or(sal_mask, bp_mask), "sal+bp"))
        cue_masks.append((edge_closed, "edges"))

        for cmask, src_name in cue_masks:
            # Raw contours
            contours, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if _is_geometrically_plausible(cnt, img_area, config):
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    wx = int(round(x / pyr_scale))
                    wy = int(round(y / pyr_scale))
                    ww = int(round(bw / pyr_scale))
                    wh = int(round(bh / pyr_scale))
                    coarse_boxes.append(((wx, wy, ww, wh), src_name, None))

            # Watershed-split contours (handles touching/overlapping fruits)
            split_masks = _watershed_split(cmask, config)
            for smask in split_masks:
                scnts, _ = cv2.findContours(smask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in scnts:
                    if _is_geometrically_plausible(cnt, img_area, config):
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        wx = int(round(x / pyr_scale))
                        wy = int(round(y / pyr_scale))
                        ww = int(round(bw / pyr_scale))
                        wh = int(round(bh / pyr_scale))
                        local_ws_mask = smask[y : y + bh, x : x + bw].copy()
                        coarse_boxes.append(((wx, wy, ww, wh), f"{src_name}+ws", local_ws_mask))

    coarse_boxes = _dedup_coarse_boxes(coarse_boxes, iou_thresh=0.65)

    # Fine-stage refinement on working image & mapping to original coordinates
    work_gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
    work_edges = _auto_canny(cv2.GaussianBlur(work_gray, (3, 3), 0))
    work_area = float(work_w * work_h)

    candidates: List[CandidateRegion] = []
    for (wx, wy, ww, wh), src, ws_mask in coarse_boxes:
        if ws_mask is not None:
            # Preserve watershed-split mask directly so touching neighbors never re-merge
            ox = max(0, int(round(wx / work_scale)))
            oy = max(0, int(round(wy / work_scale)))
            ow = min(orig_w - ox, max(8, int(round(ww / work_scale))))
            oh = min(orig_h - oy, max(8, int(round(wh / work_scale))))
            orig_mask = cv2.resize(ws_mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
            orig_cnts, _ = cv2.findContours(orig_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not orig_cnts:
                continue
            orig_cnt = max(orig_cnts, key=cv2.contourArea)

            # Edge support in working coordinates
            wx1, wy1 = min(work_w, wx + ww), min(work_h, wy + wh)
            w_bw, w_bh = wx1 - wx, wy1 - wy
            if w_bw < 8 or w_bh < 8:
                continue
            w_mask = cv2.resize(ws_mask, (w_bw, w_bh), interpolation=cv2.INTER_NEAREST)
            w_cnts, _ = cv2.findContours(w_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not w_cnts:
                continue
            perim_mask = np.zeros((w_bh, w_bw), dtype=np.uint8)
            cv2.drawContours(perim_mask, [max(w_cnts, key=cv2.contourArea)], -1, 255, 2)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            roi_edge = work_edges[wy:wy1, wx:wx1]
            perim_pixels = max(1, cv2.countNonZero(perim_mask))
            edge_hits = cv2.countNonZero(cv2.bitwise_and(perim_mask, cv2.dilate(roi_edge, kernel)))
            edge_support = edge_hits / float(perim_pixels)

            candidates.append(
                CandidateRegion(
                    bbox=(ox, oy, ow, oh),
                    mask=orig_mask,
                    contour=orig_cnt,
                    proposal_source=src,
                    boundary_edge_support=edge_support,
                )
            )
            continue

        pad_x = max(4, int(round(ww * config.roi_pad_ratio)))
        pad_y = max(4, int(round(wh * config.roi_pad_ratio)))
        x0 = max(0, wx - pad_x)
        y0 = max(0, wy - pad_y)
        x1 = min(work_w, wx + ww + pad_x)
        y1 = min(work_h, wy + wh + pad_y)
        if x1 - x0 < 12 or y1 - y0 < 12:
            continue

        roi_bgr = work_img[y0:y1, x0:x1]
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Local border-vs-center segmentation
        rh, rw = roi_bgr.shape[:2]
        b = max(2, min(rh, rw) // 10)
        b_mask = np.zeros((rh, rw), dtype=bool)
        b_mask[:b, :] = True
        b_mask[-b:, :] = True
        b_mask[:, :b] = True
        b_mask[:, -b:] = True
        bg_med = np.median(roi_lab[b_mask], axis=0)
        dist = np.linalg.norm(roi_lab - bg_med, axis=2)
        dist_u8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, fg = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        best_cnt = max(cnts, key=cv2.contourArea)
        if not _is_geometrically_plausible(best_cnt, work_area, config):
            continue

        lx, ly, lw, lh = cv2.boundingRect(best_cnt)
        fg_fill = float(cv2.contourArea(best_cnt)) / float(max(lw * lh, 1))
        if fg_fill < config.min_fg_fill_ratio or fg_fill > config.max_fg_fill_ratio:
            continue

        # Boundary edge support check
        roi_edge = work_edges[y0:y1, x0:x1]
        perim_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.drawContours(perim_mask, [best_cnt], -1, 255, 2)
        perim_pixels = max(1, cv2.countNonZero(perim_mask))
        edge_hits = cv2.countNonZero(cv2.bitwise_and(perim_mask, cv2.dilate(roi_edge, kernel)))
        edge_support = edge_hits / float(perim_pixels)

        # Map refined box to original image coordinates
        ox = max(0, int(round((x0 + lx) / work_scale)))
        oy = max(0, int(round((y0 + ly) / work_scale)))
        ow = min(orig_w - ox, max(8, int(round(lw / work_scale))))
        oh = min(orig_h - oy, max(8, int(round(lh / work_scale))))

        local_mask = fg[ly : ly + lh, lx : lx + lw]
        if work_scale < 1.0:
            orig_mask = cv2.resize(local_mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
        else:
            orig_mask = local_mask.copy()

        orig_cnts, _ = cv2.findContours(orig_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not orig_cnts:
            continue
        orig_cnt = max(orig_cnts, key=cv2.contourArea)

        candidates.append(
            CandidateRegion(
                bbox=(ox, oy, ow, oh),
                mask=orig_mask,
                contour=orig_cnt,
                proposal_source=src,
                boundary_edge_support=edge_support,
            )
        )

    return candidates

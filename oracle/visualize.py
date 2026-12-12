"""Visualization utilities for ORACLE detections and summary counts."""

from typing import Dict, Tuple
import cv2
import numpy as np

from .pipeline import OracleResult


LABEL_COLORS: Dict[str, Tuple[int, int, int]] = {
    "apple": (50, 60, 235),       # Red-crimson in BGR
    "orange": (0, 145, 255),     # Bright orange in BGR
    "ambiguous": (0, 220, 220),  # Yellow in BGR
    "unknown": (160, 160, 160),  # Gray in BGR
}


def render_annotated_image(
    image_bgr: np.ndarray,
    result: OracleResult,
    show_unknown: bool = True,
) -> np.ndarray:
    """Return a copy of image_bgr annotated with boxes, labels, scores, and counts."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 320.0)))
    font_scale = max(0.45, min(h, w) / 950.0)

    for det in result.detections:
        if det.label == "unknown" and not show_unknown:
            continue

        x, y, bw, bh = det.bbox
        color = LABEL_COLORS.get(det.label, (255, 255, 255))
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, thickness)

        text = f"#{det.id} {det.label} ({det.score:.2f})"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = max(th + 6, y)
        cv2.rectangle(canvas, (x, ty - th - 6), (x + tw + 8, ty + 2), color, -1)
        cv2.putText(
            canvas,
            text,
            (x + 4, ty - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255) if det.label != "ambiguous" else (20, 20, 20),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    # Summary HUD banner at top-left
    counts_str = " | ".join(f"{k.capitalize()}: {v}" for k, v in result.class_counts.items())
    hud_lines = [
        f"ORACLE | Total Fruits: {result.total_recognized_fruits} ({counts_str})",
        f"Uncertain (Ambiguous): {result.ambiguous_count} | Unknown: {result.unknown_count} | {result.elapsed_ms:.0f} ms",
    ]
    pad = 8
    line_h = int(24 * max(0.8, font_scale * 1.4))
    box_w = min(w - 10, max(420, int(max(len(s) for s in hud_lines) * 9.2 * max(0.8, font_scale * 1.2))))
    box_h = pad * 2 + line_h * len(hud_lines)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    for i, line in enumerate(hud_lines):
        cv2.putText(
            canvas,
            line,
            (16, 8 + pad + (i + 1) * line_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, font_scale * 0.9),
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    return canvas

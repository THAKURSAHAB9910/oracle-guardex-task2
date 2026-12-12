"""Synthetic verification tests for ORACLE classical CV pipeline."""

from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
import pytest

from oracle import OracleConfig, OraclePipeline
from oracle.exemplars import load_exemplars_from_dir
from oracle.visualize import render_annotated_image


def _draw_shaded_fruit(
    canvas: np.ndarray,
    center: tuple,
    radius: int,
    base_bgr: tuple,
    kind: str,
    rng: np.random.Generator,
) -> None:
    """Draw a shaded, textured synthetic apple, orange, or unknown object."""
    h, w = canvas.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cx, cy = center
    dx = (xx - cx).astype(np.float32)
    dy = (yy - cy).astype(np.float32)
    dist = np.sqrt(dx * dx + dy * dy)
    mask = dist <= radius
    if not np.any(mask):
        return

    # Spherical shading (top-left light source)
    nx = dx / max(radius, 1)
    ny = dy / max(radius, 1)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    light = np.clip(0.45 + 0.55 * (-0.4 * nx - 0.4 * ny + 0.82 * nz), 0.25, 1.15)

    if kind == "orange":
        # Dimpled peel texture
        noise = rng.normal(0.0, 14.0, size=(h, w)).astype(np.float32)
        tex = np.sin(xx * 0.8) * np.cos(yy * 0.8) * 10.0 + noise
    elif kind == "apple":
        # Smooth waxy skin with subtle vertical striping
        tex = np.sin(dx * 0.22) * 8.0 + rng.normal(0.0, 3.5, size=(h, w)).astype(np.float32)
    else:
        tex = rng.normal(0.0, 5.0, size=(h, w)).astype(np.float32)

    for c in range(3):
        chan = canvas[:, :, c].astype(np.float32)
        val = base_bgr[c] * light + tex
        chan[mask] = np.clip(val[mask], 0, 255)
        canvas[:, :, c] = chan.astype(np.uint8)

    if kind == "apple":
        # Small brown stem at top
        cv2.line(canvas, (cx, cy - radius + 4), (cx + 4, cy - radius - 8), (30, 55, 95), 3)


def _make_synthetic_scene(seed: int = 42):
    """Create a 900x650 tabletop scene with 5 apples, 4 oranges (2 touching), and 1 blue unknown object."""
    rng = np.random.default_rng(seed)
    h, w = 650, 900
    # Warm wooden/linen textured background with subtle illumination gradient
    bg = np.zeros((h, w, 3), dtype=np.float32)
    grad_x = np.linspace(0.92, 1.08, w, dtype=np.float32)[None, :]
    bg[:, :, 0] = 205 * grad_x
    bg[:, :, 1] = 215 * grad_x
    bg[:, :, 2] = 225 * grad_x
    bg += rng.normal(0, 4.0, size=(h, w, 3))
    scene = np.clip(bg, 0, 255).astype(np.uint8)

    # 5 Apples (mix of crimson red and red-green)
    apples = [
        ((130, 140), 46, (35, 35, 195)),
        ((295, 165), 42, (40, 45, 205)),
        ((185, 340), 48, (45, 95, 175)),
        ((470, 145), 44, (30, 38, 185)),
        ((690, 490), 45, (42, 55, 198)),
    ]
    # 4 Oranges (including a touching pair at (560, 340) & (645, 345))
    oranges = [
        ((560, 340), 44, (20, 130, 245)),
        ((646, 345), 43, (18, 125, 240)),
        ((760, 160), 47, (25, 140, 250)),
        ((330, 500), 45, (22, 132, 242)),
    ]
    # 1 Unknown distractor (bright blue circle/mug top)
    unknowns = [
        ((155, 520), 44, (205, 95, 35)),
    ]

    for center, r, col in apples:
        _draw_shaded_fruit(scene, center, r, col, "apple", rng)
    for center, r, col in oranges:
        _draw_shaded_fruit(scene, center, r, col, "orange", rng)
    for center, r, col in unknowns:
        _draw_shaded_fruit(scene, center, r, col, "unknown", rng)

    return scene, apples, oranges, unknowns


def _make_exemplars_from_crops(tmp_path: Path, config: OracleConfig):
    rng = np.random.default_rng(123)
    apple_dir = tmp_path / "apples"
    orange_dir = tmp_path / "oranges"
    apple_dir.mkdir(parents=True, exist_ok=True)
    orange_dir.mkdir(parents=True, exist_ok=True)

    apple_colors = [(35, 35, 195), (45, 90, 180), (30, 42, 205)]
    orange_colors = [(20, 130, 245), (25, 142, 250), (18, 122, 238)]

    for i, col in enumerate(apple_colors):
        patch = np.full((120, 120, 3), 215, dtype=np.uint8)
        _draw_shaded_fruit(patch, (60, 60), 44, col, "apple", rng)
        cv2.imwrite(str(apple_dir / f"apple_{i}.png"), patch)

    for i, col in enumerate(orange_colors):
        patch = np.full((120, 120, 3), 215, dtype=np.uint8)
        _draw_shaded_fruit(patch, (60, 60), 44, col, "orange", rng)
        cv2.imwrite(str(orange_dir / f"orange_{i}.png"), patch)

    return apple_dir, orange_dir


def test_pipeline_detects_apples_oranges_and_rejects_unknown(tmp_path: Path):
    config = OracleConfig()
    apple_dir, orange_dir = _make_exemplars_from_crops(tmp_path, config)
    exemplars = load_exemplars_from_dir(
        {"apple": str(apple_dir), "orange": str(orange_dir)}, config=config
    )

    scene, apples, oranges, unknowns = _make_synthetic_scene(seed=42)
    scene_copy = scene.copy()

    pipeline = OraclePipeline(exemplars=exemplars, config=config)
    result = pipeline.detect(scene)

    # Original input must remain completely unchanged
    assert np.array_equal(scene, scene_copy)

    # Adaptive weights must be normalized
    assert pytest.approx(sum(result.feature_weights.values()), rel=1e-4) == 1.0

    # Should detect 5 apples and 4 oranges (including the touching pair!)
    assert result.class_counts["apple"] == len(apples), (
        f"Expected {len(apples)} apples, got {result.class_counts['apple']} ({result.detections})"
    )
    assert result.class_counts["orange"] == len(oranges), (
        f"Expected {len(oranges)} oranges, got {result.class_counts['orange']} ({result.detections})"
    )
    assert result.total_recognized_fruits == len(apples) + len(oranges)

    # Blue distractor must NOT be classified as apple or orange
    for det in result.detections:
        cx = det.bbox[0] + det.bbox[2] / 2.0
        cy = det.bbox[1] + det.bbox[3] / 2.0
        dist_to_unknown = np.hypot(cx - unknowns[0][0][0], cy - unknowns[0][0][1])
        if dist_to_unknown < 40:
            assert det.label in ("unknown", "ambiguous")

    # Serialization & rendering checks
    json_path = tmp_path / "out.json"
    csv_path = tmp_path / "out.csv"
    result.save_json(str(json_path))
    result.save_csv(str(csv_path))
    assert json_path.exists() and json_path.stat().st_size > 0
    assert csv_path.exists() and csv_path.stat().st_size > 0

    annotated = render_annotated_image(scene, result)
    assert annotated.shape == scene.shape
    assert not np.array_equal(annotated, scene)


def test_cli_end_to_end(tmp_path: Path):
    config = OracleConfig()
    apple_dir, orange_dir = _make_exemplars_from_crops(tmp_path, config)
    scene, _, _, _ = _make_synthetic_scene(seed=7)
    img_path = tmp_path / "scene.png"
    out_dir = tmp_path / "cli_out"
    cv2.imwrite(str(img_path), scene)

    proc = subprocess.run(
        [
            sys.executable,
            "run_oracle.py",
            "--image", str(img_path),
            "--apple-crops", str(apple_dir),
            "--orange-crops", str(orange_dir),
            "--output-dir", str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert (out_dir / "scene_oracle.png").exists()
    assert (out_dir / "scene_oracle.json").exists()
    assert (out_dir / "scene_oracle.csv").exists()

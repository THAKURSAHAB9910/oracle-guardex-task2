"""Integration test for the FastAPI phone/web capture interface."""

import base64
from pathlib import Path
import cv2

import web_app
from tests.test_oracle_synthetic import _make_synthetic_scene


def test_web_app_detect_and_record(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "CAPTURES_DIR", tmp_path / "captures")

    scene, apples, oranges, _ = _make_synthetic_scene(seed=42)
    ok, buf = cv2.imencode(".png", scene)
    assert ok
    img_b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    # Use 3 apple boxes (covering both red and red-green appearances) and 2 orange boxes
    apple_boxes = [
        web_app.BoxInput(x=cx - r, y=cy - r, w=2 * r, h=2 * r)
        for (cx, cy), r, _ in apples[:3]
    ]
    orange_boxes = [
        web_app.BoxInput(x=cx - r, y=cy - r, w=2 * r, h=2 * r)
        for (cx, cy), r, _ in oranges[:2]
    ]

    resp = web_app.api_detect(
        web_app.DetectRequest(
            image_b64=img_b64,
            filename="phone_photo.png",
            apple_boxes=apple_boxes,
            orange_boxes=orange_boxes,
        )
    )

    assert resp["summary"]["class_counts"]["apple"] == len(apples)
    assert resp["summary"]["class_counts"]["orange"] == len(oranges)
    assert resp["annotated_image_b64"].startswith("data:image/png;base64,")

    saved_dir = Path(resp["saved_dir"])
    assert (saved_dir / "phone_photo_input.png").exists()
    assert (saved_dir / "phone_photo_oracle.png").exists()
    assert (saved_dir / "phone_photo_oracle.json").exists()
    assert (saved_dir / "phone_photo_oracle.csv").exists()

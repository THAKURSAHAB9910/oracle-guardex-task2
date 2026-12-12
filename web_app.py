"""Lightweight FastAPI web interface for phone/desktop photo upload, camera capture, and ORACLE detection."""

import base64
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from oracle import OracleConfig, OraclePipeline
from oracle.descriptors import extract_fingerprint
from oracle.exemplars import Exemplar, segment_exemplar_foreground
from oracle.visualize import render_annotated_image

CAPTURES_DIR = Path("captures")

app = FastAPI(title="ORACLE Mobile & Web Interface")


class BoxInput(BaseModel):
    x: int
    y: int
    w: int
    h: int


class DetectRequest(BaseModel):
    image_b64: str = Field(..., description="Base64-encoded image (with or without data URL prefix).")
    filename: Optional[str] = "capture.jpg"
    apple_boxes: List[BoxInput] = Field(..., min_length=1)
    orange_boxes: List[BoxInput] = Field(..., min_length=1)
    unknown_thresh: float = 0.45
    ambiguity_margin: float = 0.07


def _decode_b64_image(data: str) -> np.ndarray:
    payload = data.split(",", 1)[1] if "," in data else data
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Could not decode uploaded image.")
    return img


def _boxes_to_exemplars(
    image_bgr: np.ndarray,
    boxes: List[BoxInput],
    label: str,
    config: OracleConfig,
) -> List[Exemplar]:
    h, w = image_bgr.shape[:2]
    items: List[Exemplar] = []
    for b in boxes:
        ox = max(0, min(w - 1, b.x))
        oy = max(0, min(h - 1, b.y))
        ow = min(w - ox, max(0, b.w))
        oh = min(h - oy, max(0, b.h))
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
                source="web_ui",
                bbox=(ox, oy, ow, oh),
            )
        )
    if not items:
        raise ValueError(f"No valid {label} exemplar boxes (minimum 8x8 pixels).")
    return items


@app.post("/api/detect")
def api_detect(req: DetectRequest) -> dict:
    """Run ORACLE on an uploaded/captured image, record all artifacts, and return annotated PNG + JSON."""
    try:
        image_bgr = _decode_b64_image(req.image_b64)
        config = OracleConfig(
            unknown_score_threshold=req.unknown_thresh,
            ambiguity_margin=req.ambiguity_margin,
        )
        exemplars = {
            "apple": _boxes_to_exemplars(image_bgr, req.apple_boxes, "apple", config),
            "orange": _boxes_to_exemplars(image_bgr, req.orange_boxes, "orange", config),
        }
        pipeline = OraclePipeline(exemplars=exemplars, config=config)
        result = pipeline.detect(image_bgr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Record original input, annotated output, JSON, and CSV
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(req.filename or "capture").stem
    run_dir = CAPTURES_DIR / f"{stamp}_{stem}"
    run_dir.mkdir(parents=True, exist_ok=True)

    orig_path = run_dir / f"{stem}_input.png"
    out_img_path = run_dir / f"{stem}_oracle.png"
    out_json_path = run_dir / f"{stem}_oracle.json"
    out_csv_path = run_dir / f"{stem}_oracle.csv"

    cv2.imwrite(str(orig_path), image_bgr)
    annotated = render_annotated_image(image_bgr, result, show_unknown=True)
    cv2.imwrite(str(out_img_path), annotated)
    result.save_json(str(out_json_path))
    result.save_csv(str(out_csv_path))

    ok, buf = cv2.imencode(".png", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated PNG.")
    annotated_b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    payload = result.to_dict()
    payload["annotated_image_b64"] = annotated_b64
    payload["saved_dir"] = str(run_dir)
    return payload


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
  <title>ORACLE — Phone Capture &amp; Fruit Detector</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 16px; background: #111827; color: #f3f4f6; }
    h1 { font-size: 1.25rem; margin: 0 0 8px; }
    p.sub { color: #9ca3af; font-size: 0.9rem; margin: 0 0 14px; }
    .row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }
    button, label.btn { padding: 10px 14px; border-radius: 8px; border: none; font-weight: 600; cursor: pointer; font-size: 0.92rem; }
    label.btn { background: #2563eb; color: #fff; display: inline-block; }
    input[type=file] { display: none; }
    .apple-btn { background: #dc2626; color: #fff; opacity: 0.65; }
    .orange-btn { background: #ea580c; color: #fff; opacity: 0.65; }
    .active { opacity: 1; outline: 2px solid #fff; }
    .run-btn { background: #16a34a; color: #fff; }
    .clear-btn { background: #374151; color: #e5e7eb; }
    canvas { max-width: 100%; border-radius: 8px; border: 1px solid #374151; touch-action: none; background: #1f2937; }
    img#resultImg { max-width: 100%; border-radius: 8px; border: 1px solid #374151; margin-top: 10px; display: none; }
    .card { background: #1f2937; padding: 12px; border-radius: 8px; margin-top: 12px; font-size: 0.9rem; }
  </style>
</head>
<body>
  <h1>ORACLE — Classical CV Fruit Detector</h1>
  <p class="sub">1) Capture/upload a photo &nbsp; 2) Draw 1+ Apple &amp; Orange boxes &nbsp; 3) Tap Run ORACLE</p>

  <div class="row">
    <label class="btn">📷 Camera / Photo
      <input id="camInput" type="file" accept="image/*" capture="environment" />
    </label>
    <label class="btn" style="background:#4f46e5;">🖼 Gallery Upload
      <input id="fileInput" type="file" accept="image/*" />
    </label>
  </div>

  <div class="row">
    <button id="modeApple" class="apple-btn active" type="button">Draw Apple (<span id="cntA">0</span>)</button>
    <button id="modeOrange" class="orange-btn" type="button">Draw Orange (<span id="cntO">0</span>)</button>
    <button id="clearBtn" class="clear-btn" type="button">Clear Boxes</button>
    <button id="runBtn" class="run-btn" type="button">Run ORACLE</button>
  </div>

  <canvas id="canvas"></canvas>
  <div id="status" class="card">Upload or capture a photo to begin.</div>
  <img id="resultImg" alt="Annotated Result" />

  <script>
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    const statusEl = document.getElementById('status');
    const resultImg = document.getElementById('resultImg');
    let img = null, imgB64 = '', fileName = 'capture.jpg';
    let mode = 'apple', appleBoxes = [], orangeBoxes = [];
    let drawing = false, startX = 0, startY = 0, curBox = null;

    function updateCounts() {
      document.getElementById('cntA').textContent = appleBoxes.length;
      document.getElementById('cntO').textContent = orangeBoxes.length;
    }

    document.getElementById('modeApple').onclick = () => {
      mode = 'apple';
      document.getElementById('modeApple').classList.add('active');
      document.getElementById('modeOrange').classList.remove('active');
    };
    document.getElementById('modeOrange').onclick = () => {
      mode = 'orange';
      document.getElementById('modeOrange').classList.add('active');
      document.getElementById('modeApple').classList.remove('active');
    };
    document.getElementById('clearBtn').onclick = () => {
      appleBoxes = []; orangeBoxes = []; updateCounts(); redraw();
    };

    function handleFile(file) {
      if (!file) return;
      fileName = file.name || 'capture.jpg';
      const reader = new FileReader();
      reader.onload = (ev) => {
        imgB64 = ev.target.result;
        img = new Image();
        img.onload = () => {
          canvas.width = img.width;
          canvas.height = img.height;
          appleBoxes = []; orangeBoxes = []; updateCounts();
          resultImg.style.display = 'none';
          redraw();
          statusEl.textContent = `Loaded ${fileName} (${img.width}x${img.height}). Draw Apple & Orange exemplar boxes.`;
        };
        img.src = imgB64;
      };
      reader.readAsDataURL(file);
    }

    document.getElementById('camInput').onchange = (e) => handleFile(e.target.files[0]);
    document.getElementById('fileInput').onchange = (e) => handleFile(e.target.files[0]);

    function getPos(evt) {
      const rect = canvas.getBoundingClientRect();
      const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
      const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
      return {
        x: Math.round((clientX - rect.left) * (canvas.width / rect.width)),
        y: Math.round((clientY - rect.top) * (canvas.height / rect.height)),
      };
    }

    function startDraw(e) {
      if (!img) return;
      e.preventDefault();
      drawing = true;
      const p = getPos(e);
      startX = p.x; startY = p.y;
      curBox = { x: p.x, y: p.y, w: 0, h: 0 };
    }
    function moveDraw(e) {
      if (!drawing) return;
      e.preventDefault();
      const p = getPos(e);
      curBox = {
        x: Math.min(startX, p.x),
        y: Math.min(startY, p.y),
        w: Math.abs(p.x - startX),
        h: Math.abs(p.y - startY),
      };
      redraw();
    }
    function endDraw(e) {
      if (!drawing) return;
      drawing = false;
      if (curBox && curBox.w >= 10 && curBox.h >= 10) {
        if (mode === 'apple') appleBoxes.push(curBox);
        else orangeBoxes.push(curBox);
        updateCounts();
      }
      curBox = null;
      redraw();
    }

    canvas.addEventListener('mousedown', startDraw);
    canvas.addEventListener('mousemove', moveDraw);
    window.addEventListener('mouseup', endDraw);
    canvas.addEventListener('touchstart', startDraw, { passive: false });
    canvas.addEventListener('touchmove', moveDraw, { passive: false });
    window.addEventListener('touchend', endDraw);

    function redraw() {
      if (!img) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      const lw = Math.max(3, Math.round(canvas.width / 250));
      ctx.lineWidth = lw;
      ctx.strokeStyle = '#ef4444';
      appleBoxes.forEach(b => ctx.strokeRect(b.x, b.y, b.w, b.h));
      ctx.strokeStyle = '#f97316';
      orangeBoxes.forEach(b => ctx.strokeRect(b.x, b.y, b.w, b.h));
      if (curBox) {
        ctx.strokeStyle = mode === 'apple' ? '#fca5a5' : '#fdba74';
        ctx.strokeRect(curBox.x, curBox.y, curBox.w, curBox.h);
      }
    }

    document.getElementById('runBtn').onclick = async () => {
      if (!imgB64) { statusEl.textContent = 'Please upload or capture a photo first.'; return; }
      if (!appleBoxes.length || !orangeBoxes.length) {
        statusEl.textContent = 'Draw at least 1 Apple box and 1 Orange box first.';
        return;
      }
      statusEl.textContent = 'Running ORACLE classical CV pipeline...';
      try {
        const res = await fetch('/api/detect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image_b64: imgB64, filename: fileName, apple_boxes: appleBoxes, orange_boxes: orangeBoxes }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Detection failed');
        const s = data.summary;
        statusEl.innerHTML = `<b>Saved to:</b> ${data.saved_dir}<br><b>Recognized Fruits:</b> ${s.total_recognized_fruits} (Apples: ${s.class_counts.apple || 0}, Oranges: ${s.class_counts.orange || 0})<br><b>Ambiguous:</b> ${s.ambiguous_count} | <b>Unknown:</b> ${s.unknown_count} | <b>Time:</b> ${s.elapsed_ms} ms`;
        resultImg.src = data.annotated_image_b64;
        resultImg.style.display = 'block';
      } catch (err) {
        statusEl.textContent = 'Error: ' + err.message;
      }
    };
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(_INDEX_HTML)

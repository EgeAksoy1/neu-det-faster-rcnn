import ctypes
import gc
import io
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

from config import Config


_session = None
_infer_lock = threading.Lock()


def _log_ram(stage: str) -> None:
    """Linux üzerinde anlık (VmRSS) ve tepe (VmHWM) bellek kullanımını Render loglarına yazar."""
    if not sys.platform.startswith("linux"):
        return
    try:
        rss = hwm = "?"
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss = f"{int(line.split()[1]) / 1024:.1f} MB"
                elif line.startswith("VmHWM:"):
                    hwm = f"{int(line.split()[1]) / 1024:.1f} MB"
        print(f"[RAM] {stage}: RSS={rss} | Peak={hwm}", flush=True)
    except Exception:
        pass


def _trim_memory() -> None:
    """Çöp toplayıcıyı çalıştırır ve Linux üzerinde boşalan RAM'i işletim sistemine geri verir."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def ensure_model_file() -> Path:
    """ONNX model dosyası diskte yoksa MODEL_URL üzerinden indirir."""
    model_path = Config.MODEL_PATH
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path

    if not Config.MODEL_URL:
        raise FileNotFoundError(
            f"ONNX model not found at {model_path} and MODEL_URL is not configured."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".onnx.tmp")

    with requests.get(Config.MODEL_URL, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)

    os.replace(tmp_path, model_path)
    return model_path


def get_session() -> ort.InferenceSession:
    """Render 512 MB RAM sınırı için bellek dostu tekil ONNX oturumunu döndürür."""
    global _session
    if _session is not None:
        return _session

    with _infer_lock:
        if _session is None:
            _log_ram("before_model_load")
            model_path = ensure_model_file()
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            sess_opts.enable_mem_pattern = False
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            )

            _session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            _trim_memory()
            _log_ram("after_model_load")

    return _session


def _encode_png(image: Image.Image) -> bytes:
    """PIL görselini optimize edilmiş PNG baytlarına çevirir."""
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _draw_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Yalnızca modelin tespit ettiği kusur kutularını ve etiketlerini çizer."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    width, height = annotated.size

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["label"]
        score = det["score"]
        color = Config.CLASS_COLORS.get(label, "#E63946")

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        text = f"{label} {score:.2f}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]

        pad = 2
        box_top = y1 - th - pad * 2
        if box_top < 0:
            box_top = min(y1, height - th - pad * 2)
        box_left = max(0, min(x1, width - tw - pad * 2))

        draw.rectangle(
            [box_left, box_top, box_left + tw + pad * 2, box_top + th + pad * 2],
            fill=color,
        )
        draw.text((box_left + pad, box_top + pad), text, fill="#FFFFFF", font=font)

    return annotated


def run_inference(
    image_bytes: bytes,
    score_threshold: float = Config.DEFAULT_SCORE_THRESHOLD,
) -> dict[str, Any]:
    """Görsel üzerinde E1 ONNX modeliyle kusur tespiti yapar ve sonuç paketini döndürür."""
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

    max_side = max(img.size)
    if max_side > Config.MAX_IMAGE_SIDE:
        scale = Config.MAX_IMAGE_SIDE / float(max_side)
        new_size = (
            max(1, int(round(img.width * scale))),
            max(1, int(round(img.height * scale))),
        )
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    width, height = img.size
    original_png = _encode_png(img)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    img_np = np.transpose(arr, (2, 0, 1))
    del arr

    session = get_session()

    with _infer_lock:
        t0 = time.perf_counter()
        boxes, labels, scores = session.run(None, {"image": img_np})
        inference_ms = (time.perf_counter() - t0) * 1000.0

    del img_np

    detections: list[dict[str, Any]] = []
    for box, cls_id, score in zip(boxes, labels, scores):
        score_f = float(score)
        if score_f < score_threshold:
            continue

        x1 = float(np.clip(box[0], 0, width))
        y1 = float(np.clip(box[1], 0, height))
        x2 = float(np.clip(box[2], 0, width))
        y2 = float(np.clip(box[3], 0, height))
        cls_int = int(cls_id)

        detections.append(
            {
                "class_id": cls_int,
                "label": Config.CLASS_NAMES.get(cls_int, f"class_{cls_int}"),
                "score": round(score_f, 4),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )

    detections.sort(key=lambda d: d["score"], reverse=True)

    annotated_img = _draw_detections(img, detections)
    result_png = _encode_png(annotated_img)

    del annotated_img, img, boxes, labels, scores
    _trim_memory()
    _log_ram("after_inference")

    return {
        "original_png": original_png,
        "result_png": result_png,
        "detections": detections,
        "defect_count": len(detections),
        "inference_ms": round(inference_ms, 1),
        "image_width": width,
        "image_height": height,
    }
"""Image helpers for shadow mode: tight crop around the cat, upscale, JPEG with EXIF date.

The Roboflow test showed that a tight crop around the cat, scaled UP to 768 px, works
much better than the coarse 384x360 strip the original pipeline sends.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

EXIF_DATETIME = 0x0132           # IFD0 DateTime
EXIF_IFD_POINTER = 0x8769
EXIF_DATETIME_ORIGINAL = 0x9003  # Exif IFD DateTimeOriginal
EXIF_SUBSEC_ORIGINAL = 0x9291


def yolo_box_to_frame(x: float, y: float, w: float, h: float, frame_shape: tuple,
                      model_size_hw: tuple[int, int]) -> tuple[float, float, float, float]:
    """YOLO boxes are in model-input pixels (frame is resized, not letterboxed). Convert to frame pixels."""
    fh, fw = frame_shape[:2]
    mh, mw = model_size_hw
    sx, sy = fw / mw, fh / mh
    return x * sx, y * sy, w * sx, h * sy


def crop_square(frame: np.ndarray, box_xywh: tuple[float, float, float, float],
                margin: float, size: int) -> np.ndarray:
    """Square crop centred on the box (side = longest box side * margin), resized to size x size."""
    fh, fw = frame.shape[:2]
    x, y, w, h = box_xywh
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * margin
    x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
    x1 = int(min(fw, cx + side / 2)); y1 = int(min(fh, cy + side / 2))
    if x1 - x0 < 2 or y1 - y0 < 2:
        crop = frame
    else:
        crop = frame[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = size / max(ch, cw)
    interp = cv2.INTER_LANCZOS4 if scale > 1 else cv2.INTER_AREA
    return cv2.resize(crop, (max(1, round(cw * scale)), max(1, round(ch * scale))), interpolation=interp)


def similarity_thumb(image: np.ndarray, size: int = 96) -> np.ndarray:
    """Small grayscale version for fast SSIM comparisons on the Pi."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def is_similar(thumb_a: np.ndarray | None, thumb_b: np.ndarray, threshold: float) -> bool:
    if thumb_a is None:
        return False
    return ssim(thumb_a, thumb_b, data_range=255) > threshold


def encode_jpeg(image: np.ndarray, ts: datetime, quality: int = 85) -> bytes:
    """JPEG bytes (same colour handling as the original pipeline: cv2.imencode) with EXIF date."""
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    pil = Image.open(io.BytesIO(buf.tobytes()))
    exif = Image.Exif()
    stamp = ts.strftime("%Y:%m:%d %H:%M:%S")
    exif[EXIF_DATETIME] = stamp
    exif_ifd = exif.get_ifd(EXIF_IFD_POINTER)
    exif_ifd[EXIF_DATETIME_ORIGINAL] = stamp
    exif_ifd[EXIF_SUBSEC_ORIGINAL] = f"{ts.microsecond // 1000:03d}"
    out = io.BytesIO()
    pil.save(out, "JPEG", quality=quality, exif=exif)  # re-encode keeps quality close to original
    return out.getvalue()


def frame_path(base_dir: str | Path, ts: datetime, event_id: int, frame_no: int, sent: bool) -> Path:
    """runtime/shadow/2026-12-09/2026-12-09_03-14-22-123_ev0042_f2.jpg (unsent frames get suffix _x)."""
    day_dir = Path(base_dir) / ts.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if sent else "_x"
    return day_dir / f"{ts.strftime('%Y-%m-%d_%H-%M-%S')}-{ts.microsecond // 1000:03d}_ev{event_id:04d}_f{frame_no}{suffix}.jpg"

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image
import pyautogui


@dataclass
class ScreenCapture:
    ts: float
    width: int
    height: int
    jpeg_b64: str


def capture_screen(max_width: int = 1024, jpeg_quality: int = 70) -> ScreenCapture:
    """
    Captures full screen and returns base64 JPEG.
    """
    ts = time.time()
    img = pyautogui.screenshot()
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)

    w, h = img.size
    if max_width and w > max_width:
        new_w = max_width
        new_h = int(h * (new_w / w))
        img = img.resize((new_w, new_h), Image.LANCZOS)
        w, h = img.size

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    jpeg_bytes = buf.getvalue()
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return ScreenCapture(ts=ts, width=w, height=h, jpeg_b64=b64)


def capture_screen_pil() -> Image.Image:
    """
    Full-resolution capture for evaluator diffs.
    """
    img = pyautogui.screenshot()
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    return img.convert("RGB")


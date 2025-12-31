from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image


@dataclass(frozen=True)
class Screenshot:
    png_base64: str
    size: Tuple[int, int]


def _resize_keep_aspect(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    if w >= h:
        new_w = max_side
        new_h = int(h * (max_side / w))
    else:
        new_h = max_side
        new_w = int(w * (max_side / h))
    return img.resize((max(new_w, 1), max(new_h, 1)), resample=Image.BICUBIC)


def capture_screen_base64_png(
    *,
    max_side: int = 1024,
    quality_hint: Optional[int] = None,
) -> Screenshot:
    """
    画面スクリーンショットを取得し、OpenAI Visionに渡しやすいbase64 PNGにして返す。
    """
    import pyautogui

    img = pyautogui.screenshot()
    img = img.convert("RGB")
    img = _resize_keep_aspect(img, max_side=max_side)

    buf = io.BytesIO()
    save_kwargs = {}
    if isinstance(quality_hint, int):
        save_kwargs["compress_level"] = max(0, min(9, int((100 - quality_hint) / 11)))
    img.save(buf, format="PNG", **save_kwargs)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return Screenshot(png_base64=b64, size=img.size)


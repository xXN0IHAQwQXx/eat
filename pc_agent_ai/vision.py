from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Tuple

from PIL import Image  # type: ignore
import mss  # type: ignore


@dataclass(frozen=True)
class VisionFrame:
    width: int
    height: int
    png_b64: str


class Vision:
    """
    Captures the primary monitor as PNG (base64).
    """

    def __init__(self, max_dim: int = 1280) -> None:
        self._max_dim = max(320, int(max_dim))

    def capture(self) -> VisionFrame:
        with mss.mss() as sct:
            mon = sct.monitors[1]  # primary
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.rgb)

        img = self._downscale(img, self._max_dim)
        w, h = img.size
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return VisionFrame(width=int(w), height=int(h), png_b64=png_b64)

    def _downscale(self, img: Image.Image, max_dim: int) -> Image.Image:
        w, h = img.size
        if max(w, h) <= max_dim:
            return img
        if w >= h:
            nw = max_dim
            nh = int(h * (max_dim / w))
        else:
            nh = max_dim
            nw = int(w * (max_dim / h))
        return img.resize((max(1, nw), max(1, nh)), resample=Image.BILINEAR)


from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PIL import Image, ImageChops, ImageStat


@dataclass
class EvaluationResult:
    changed: bool
    diff_score: float
    summary: str


class Evaluator:
    """
    Heuristic evaluation based on screenshot differences.
    """

    def __init__(self, diff_threshold: float = 3.0) -> None:
        self._threshold = float(diff_threshold)

    def evaluate(self, before: Image.Image, after: Image.Image) -> EvaluationResult:
        b = before.convert("RGB")
        a = after.convert("RGB")
        if b.size != a.size:
            a = a.resize(b.size)

        diff = ImageChops.difference(b, a)
        stat = ImageStat.Stat(diff)
        mean = stat.mean  # [R,G,B]
        score = float(sum(mean) / 3.0)
        changed = score >= self._threshold
        summary = "screen_changed" if changed else "screen_no_significant_change"
        return EvaluationResult(changed=changed, diff_score=score, summary=summary)


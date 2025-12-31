from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from evaluator import EvaluationResult


@dataclass
class Reflection:
    notes: str


class Reflector:
    """
    Produces short memory notes for the next planning step.
    """

    def __init__(self) -> None:
        self._notes = ""

    def get_notes(self) -> str:
        return self._notes

    def reflect(self, action_json: Dict[str, Any], evaluation: EvaluationResult) -> Reflection:
        plan = str(action_json.get("plan", "")).strip()
        if evaluation.changed:
            self._notes = f"Last plan: {plan}. Result: {evaluation.summary} (diff={evaluation.diff_score:.2f}). Continue."
        else:
            self._notes = (
                f"Last plan: {plan}. Result: {evaluation.summary} (diff={evaluation.diff_score:.2f}). "
                "Try a different small step or add a wait."
            )
        return Reflection(notes=self._notes)


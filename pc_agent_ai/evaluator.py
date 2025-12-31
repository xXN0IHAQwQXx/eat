from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

from openai import OpenAI  # type: ignore

from vision import VisionFrame


class EvaluatorError(RuntimeError):
    pass


_EVAL_SCHEMA: Dict[str, Any] = {
    "name": "pc_agent_eval",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "done": {"type": "boolean"},
            "notes": {"type": "string"}
        },
        "required": ["done", "notes"],
    },
}


@dataclass(frozen=True)
class EvalResult:
    done: bool
    notes: str


@dataclass(frozen=True)
class EvaluatorConfig:
    model: str
    temperature: float


class Evaluator:
    """
    Evaluate module.
    Returns whether the task seems done, and notes.
    """

    def __init__(self, client: OpenAI, cfg: EvaluatorConfig) -> None:
        self._client = client
        self._cfg = cfg

    def evaluate(self, user_request: str, last_plan_json: str, after: Optional[VisionFrame]) -> EvalResult:
        sys_prompt = (
            "You are an evaluator for a Windows 11 PC operation agent.\n"
            "Decide if the user's request appears completed based on the latest plan/actions and the latest screenshot.\n"
            "Output ONLY JSON matching the schema.\n"
        )

        user_text = (
            f"User request:\n{user_request}\n\n"
            f"Last plan/actions JSON (executed):\n{last_plan_json}\n"
        )

        parts = [{"type": "text", "text": user_text}]
        if after is not None:
            parts.append({"type": "input_image", "image_url": f"data:image/png;base64,{after.png_b64}"})

        try:
            resp = self._client.responses.create(
                model=self._cfg.model,
                temperature=float(self._cfg.temperature),
                max_output_tokens=300,
                response_format={"type": "json_schema", "json_schema": _EVAL_SCHEMA},
                input=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": parts},
                ],
            )
            text = resp.output_text.strip()
        except Exception as e:
            raise EvaluatorError(f"OpenAI evaluate failed: {e}") from e

        try:
            obj = json.loads(text)
        except Exception as e:
            raise EvaluatorError(f"Evaluator output invalid JSON: {e}") from e
        if not isinstance(obj, dict) or "done" not in obj or "notes" not in obj:
            raise EvaluatorError("Evaluator JSON missing required keys")
        return EvalResult(done=bool(obj["done"]), notes=str(obj["notes"]))


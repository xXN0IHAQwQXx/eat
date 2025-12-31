from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict

from openai import OpenAI  # type: ignore

from evaluator import EvalResult


class ReflectorError(RuntimeError):
    pass


_REFLECT_SCHEMA: Dict[str, Any] = {
    "name": "pc_agent_reflection",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reflection": {"type": "string"}
        },
        "required": ["reflection"],
    },
}


@dataclass(frozen=True)
class ReflectorConfig:
    model: str
    temperature: float


class Reflector:
    """
    Reflect module.
    Produces a short memory string to guide the next cycle.
    """

    def __init__(self, client: OpenAI, cfg: ReflectorConfig) -> None:
        self._client = client
        self._cfg = cfg

    def reflect(self, user_request: str, last_plan_json: str, eval_result: EvalResult, prev_memory: str) -> str:
        sys_prompt = (
            "You are a reflection module for a Windows 11 PC operation agent.\n"
            "Write a short memory to help the next Plan step: what worked, what failed, what to try next.\n"
            "Keep it concise.\n"
            "Output ONLY JSON.\n"
        )
        user_text = (
            f"User request:\n{user_request}\n\n"
            f"Executed plan/actions JSON:\n{last_plan_json}\n\n"
            f"Evaluation:\n{eval_result.notes}\nDone={eval_result.done}\n\n"
            f"Previous memory:\n{prev_memory}\n"
        )
        try:
            resp = self._client.responses.create(
                model=self._cfg.model,
                temperature=float(self._cfg.temperature),
                max_output_tokens=250,
                response_format={"type": "json_schema", "json_schema": _REFLECT_SCHEMA},
                input=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": [{"type": "text", "text": user_text}]},
                ],
            )
            text = resp.output_text.strip()
        except Exception as e:
            raise ReflectorError(f"OpenAI reflection failed: {e}") from e

        try:
            obj = json.loads(text)
        except Exception as e:
            raise ReflectorError(f"Reflector output invalid JSON: {e}") from e
        if not isinstance(obj, dict) or "reflection" not in obj:
            raise ReflectorError("Reflector JSON missing 'reflection'")
        return str(obj["reflection"])


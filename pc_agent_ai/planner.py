from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI  # type: ignore

from vision import VisionFrame


class PlannerError(RuntimeError):
    pass


_ACTION_SCHEMA: Dict[str, Any] = {
    "name": "pc_agent_action_plan",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "plan": {"type": "string"},
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "type": {"type": "string", "enum": ["move", "click", "type", "wait"]},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "text": {"type": "string"},
                        "ms": {"type": "integer"},
                        "button": {"type": "string"},
                        "clicks": {"type": "integer"},
                        "interval_ms": {"type": "integer"}
                    },
                    "required": ["type"]
                }
            }
        },
        "required": ["plan", "actions"],
    },
}


@dataclass(frozen=True)
class PlannerConfig:
    model: str
    temperature: float
    max_actions_per_cycle: int


class Planner:
    """
    Decision module.
    Must output ONLY the required JSON action plan.
    """

    def __init__(self, client: OpenAI, cfg: PlannerConfig) -> None:
        self._client = client
        self._cfg = cfg

    def plan(self, user_request: str, vision: Optional[VisionFrame], memory: str) -> str:
        sys_prompt = (
            "You are a Windows 11 PC operation agent brain.\n"
            "You MUST output ONLY valid JSON matching the schema.\n"
            "Do not include markdown, explanations, code fences, or extra keys.\n"
            "Safety:\n"
            "- Keep actions minimal.\n"
            "- Prefer small steps with waits.\n"
            "- If unsure, output an empty actions list and explain uncertainty in 'plan'.\n"
            "Action types:\n"
            "- move: requires x,y.\n"
            "- click: optional x,y; optional button/clicks/interval_ms.\n"
            "- type: requires text.\n"
            "- wait: requires ms.\n"
        )

        user_parts: List[Dict[str, Any]] = [{"type": "text", "text": f"User request:\n{user_request}\n\nMemory:\n{memory}\n"}]
        if vision is not None:
            user_parts.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{vision.png_b64}",
                }
            )
            user_parts.append(
                {
                    "type": "text",
                    "text": f"Screenshot size (after downscale): {vision.width}x{vision.height}\n"
                            "Coordinates in actions must be within the CURRENT screen coordinate system.\n",
                }
            )

        # Prefer Responses API with JSON schema; fallback to Chat Completions JSON mode.
        try:
            resp = self._client.responses.create(
                model=self._cfg.model,
                temperature=float(self._cfg.temperature),
                max_output_tokens=800,
                response_format={"type": "json_schema", "json_schema": _ACTION_SCHEMA},
                input=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_parts},
                ],
            )
            text = resp.output_text
        except Exception:
            try:
                resp2 = self._client.chat.completions.create(
                    model=self._cfg.model,
                    temperature=float(self._cfg.temperature),
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": [{"type": "text", "text": user_parts[0]["text"]}]},
                    ],
                )
                text = resp2.choices[0].message.content or ""
            except Exception as e:
                raise PlannerError(f"OpenAI request failed: {e}") from e

        text = text.strip()
        self._validate_and_limit(text)
        return text

    def _validate_and_limit(self, plan_json: str) -> None:
        try:
            obj = json.loads(plan_json)
        except Exception as e:
            raise PlannerError(f"Planner output is not valid JSON: {e}") from e
        if not isinstance(obj, dict):
            raise PlannerError("Planner JSON root must be object")
        if "plan" not in obj or "actions" not in obj:
            raise PlannerError("Planner JSON must contain 'plan' and 'actions'")
        actions = obj.get("actions")
        if not isinstance(actions, list):
            raise PlannerError("'actions' must be a list")
        if len(actions) > int(self._cfg.max_actions_per_cycle):
            raise PlannerError(f"Too many actions: {len(actions)} > {self._cfg.max_actions_per_cycle}")


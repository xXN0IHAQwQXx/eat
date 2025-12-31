from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from vision import ScreenCapture


class PlannerError(RuntimeError):
    pass


_JSON_RE = re.compile(r"\{[\s\S]*\}\s*$")


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    m = _JSON_RE.search(text)
    if m:
        return m.group(0).strip()
    raise PlannerError("Model output was not JSON.")


def _validate_action_json(obj: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        raise PlannerError("Action output is not an object.")
    if "plan" not in obj or "actions" not in obj:
        raise PlannerError("JSON must contain 'plan' and 'actions'.")
    if not isinstance(obj["plan"], str):
        raise PlannerError("'plan' must be a string.")
    if not isinstance(obj["actions"], list):
        raise PlannerError("'actions' must be an array.")
    for i, a in enumerate(obj["actions"]):
        if not isinstance(a, dict):
            raise PlannerError(f"actions[{i}] is not an object.")
        t = a.get("type")
        if t not in ("move", "click", "type", "wait"):
            raise PlannerError(f"actions[{i}].type invalid: {t}")
        if t == "move":
            if not isinstance(a.get("x"), int) or not isinstance(a.get("y"), int):
                raise PlannerError(f"actions[{i}] move requires int x,y")
        if t == "type":
            if not isinstance(a.get("text"), str):
                raise PlannerError(f"actions[{i}] type requires text string")
        if t == "wait":
            if not isinstance(a.get("ms"), int):
                raise PlannerError(f"actions[{i}] wait requires ms int")
    return obj


@dataclass
class PlannerConfig:
    model: str
    timeout_seconds: int
    max_output_tokens: int
    max_actions_per_step: int


class Planner:
    """
    Pure decision logic: produces action JSON only.
    """

    def __init__(self, client: OpenAI, cfg: PlannerConfig) -> None:
        self._client = client
        self._cfg = cfg

    def plan(
        self,
        goal: str,
        screen: ScreenCapture,
        step_index: int,
        memory_notes: str,
        recent_chat: List[Tuple[str, str]],
    ) -> Dict[str, Any]:
        system_prompt = (
            "You are a Windows 11 GUI operating agent. "
            "You MUST output ONLY a JSON object with exactly the following schema:\n"
            "{\n"
            '  "plan": "string",\n'
            '  "actions": [\n'
            '    {"type":"move","x":100,"y":200},\n'
            '    {"type":"click"},\n'
            '    {"type":"type","text":"hello"},\n'
            '    {"type":"wait","ms":500}\n'
            "  ]\n"
            "}\n"
            "Rules:\n"
            f"- actions length MUST be <= {self._cfg.max_actions_per_step}\n"
            "- Coordinates are screen pixel coordinates (absolute).\n"
            "- Prefer small, safe steps. Use wait when needed.\n"
            "- Do not include markdown, code fences, or any extra keys.\n"
        )

        chat_lines = []
        for role, content in recent_chat[-10:]:
            chat_lines.append(f"{role}: {content}")
        chat_text = "\n".join(chat_lines).strip()

        user_prompt = (
            f"Goal: {goal}\n"
            f"Step: {step_index}\n"
            f"Memory: {memory_notes}\n"
            f"Recent chat:\n{chat_text}\n"
            "Current screen is provided as an image. "
            "Decide the next plan/actions to progress the goal."
        )

        image_url = f"data:image/jpeg;base64,{screen.jpeg_b64}"

        resp = self._client.responses.create(
            model=self._cfg.model,
            max_output_tokens=self._cfg.max_output_tokens,
            input=[
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "input_image", "image_url": image_url},
                    ],
                },
            ],
            timeout=self._cfg.timeout_seconds,
        )

        text = (resp.output_text or "").strip()
        if not text:
            raise PlannerError("Empty model output.")
        json_text = _extract_json(text)
        try:
            obj = json.loads(json_text)
        except Exception as e:
            raise PlannerError(f"JSON parse failed: {e}") from e
        return _validate_action_json(obj)


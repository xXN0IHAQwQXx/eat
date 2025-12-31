from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from state import AgentContext, ChatMessage


class PlannerError(Exception):
    pass


@dataclass(frozen=True)
class PlanResult:
    plan_json: Dict[str, Any]
    raw_text: str


_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}\s*$")


def _extract_json_object(text: str) -> Dict[str, Any]:
    s = text.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = _JSON_OBJECT_RE.search(s)
    if not m:
        raise PlannerError("Model output was not valid JSON.")
    try:
        return json.loads(m.group(0))
    except Exception as e:
        raise PlannerError(f"Failed to parse JSON: {e}") from e


def _validate_action_json(obj: Dict[str, Any]) -> None:
    if not isinstance(obj, dict):
        raise PlannerError("Plan JSON must be an object.")
    if "plan" not in obj or "actions" not in obj:
        raise PlannerError("Plan JSON must have 'plan' and 'actions'.")
    if not isinstance(obj["plan"], str):
        raise PlannerError("'plan' must be a string.")
    if not isinstance(obj["actions"], list):
        raise PlannerError("'actions' must be a list.")
    for a in obj["actions"]:
        if not isinstance(a, dict):
            raise PlannerError("Each action must be an object.")
        t = a.get("type")
        if t not in ("move", "click", "type", "wait"):
            raise PlannerError(f"Unsupported action type: {t}")
        if t == "move":
            if not (isinstance(a.get("x"), int) and isinstance(a.get("y"), int)):
                raise PlannerError("move requires integer x,y")
        if t == "type":
            if not isinstance(a.get("text"), str):
                raise PlannerError("type requires text string")
        if t == "wait":
            if not isinstance(a.get("ms"), int):
                raise PlannerError("wait requires ms integer")


def build_planner_messages(
    *,
    user_instruction: str,
    chat_history: List[ChatMessage],
    ctx: AgentContext,
) -> List[Dict[str, str]]:
    system = (
        "あなたはWindows 11上で動作するPC操作エージェントのプランナーです。"
        "必ず次のJSONスキーマのJSONのみを出力してください。説明文・コードフェンス・前置きは禁止。\n\n"
        "{\n"
        '  "plan": "何をするか",\n'
        '  "actions": [\n'
        '    {"type": "move", "x": 100, "y": 200},\n'
        '    {"type": "click"},\n'
        '    {"type": "type", "text": "hello"},\n'
        '    {"type": "wait", "ms": 500}\n'
        "  ]\n"
        "}\n\n"
        "制約:\n"
        "- actionsは最大40個。\n"
        "- 画面座標は整数。\n"
        "- 可能なら安全に小さなステップで進める。\n"
        "- 不確実な場合は wait で止めて次の観察に回す。\n"
    )

    history_lines: List[str] = []
    for m in chat_history[-20:]:
        if m.role not in ("user", "assistant", "system"):
            continue
        history_lines.append(f"{m.role}: {m.content}")
    history_text = "\n".join(history_lines).strip()

    last_eval = json.dumps(ctx.last_eval, ensure_ascii=False) if ctx.last_eval is not None else ""
    last_ref = json.dumps(ctx.last_reflection, ensure_ascii=False) if ctx.last_reflection is not None else ""

    user = (
        "ユーザー指示:\n"
        f"{user_instruction}\n\n"
        "会話履歴(最新付近):\n"
        f"{history_text}\n\n"
        "直前の評価:\n"
        f"{last_eval}\n\n"
        "直前の内省:\n"
        f"{last_ref}\n\n"
        "次に実行すべき行動JSONのみを出力してください。"
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def plan_actions(
    *,
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    screenshot_b64_png: Optional[str],
    timeout_sec: int,
    max_output_tokens: int,
    temperature: float,
) -> PlanResult:
    """
    OpenAIから「行動JSONのみ」を取得する。判断ロジックのみ（実行はexecutorに委譲）。
    """
    input_payload: List[Dict[str, Any]] = []
    input_payload.append({"role": "system", "content": messages[0]["content"]})

    user_content: List[Dict[str, Any]] = [{"type": "input_text", "text": messages[1]["content"]}]
    if screenshot_b64_png:
        user_content.append(
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{screenshot_b64_png}",
            }
        )
    input_payload.append({"role": "user", "content": user_content})

    resp = client.responses.create(
        model=model,
        input=input_payload,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        timeout=timeout_sec,
    )

    raw_text = ""
    for out in getattr(resp, "output", []) or []:
        for c in getattr(out, "content", []) or []:
            if getattr(c, "type", None) == "output_text":
                raw_text += getattr(c, "text", "") or ""
    if not raw_text.strip():
        raw_text = getattr(resp, "output_text", "") or ""

    obj = _extract_json_object(raw_text)
    _validate_action_json(obj)
    return PlanResult(plan_json=obj, raw_text=raw_text)


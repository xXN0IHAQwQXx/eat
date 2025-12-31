from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI

from state import AgentContext, ChatMessage


class ReflectorError(Exception):
    pass


@dataclass(frozen=True)
class ReflectionResult:
    reflection_json: Dict[str, Any]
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
        raise ReflectorError("Model output was not valid JSON.")
    try:
        return json.loads(m.group(0))
    except Exception as e:
        raise ReflectorError(f"Failed to parse JSON: {e}") from e


def build_reflector_messages(
    *,
    user_instruction: str,
    chat_history: List[ChatMessage],
    ctx: AgentContext,
    last_plan_json: Optional[Dict[str, Any]],
    last_eval_json: Optional[Dict[str, Any]],
    exec_error: Optional[str],
) -> List[Dict[str, str]]:
    system = (
        "あなたはPC操作エージェントの内省器です。必ずJSONのみを出力してください。説明は禁止。\n\n"
        "{\n"
        '  "summary": "今起きたことの短い要約",\n'
        '  "risk": "安全上の懸念があれば短く",\n'
        '  "next_hint": "次の計画に役立つ短いヒント"\n'
        "}\n\n"
        "ルール:\n"
        "- 可能なら安全優先で小刻み。\n"
        "- 不確実なら wait を推奨。\n"
        "- 追加の行動案は書かない（plannerが決める）。\n"
    )

    history_lines: List[str] = []
    for m in chat_history[-20:]:
        if m.role not in ("user", "assistant", "system"):
            continue
        history_lines.append(f"{m.role}: {m.content}")
    history_text = "\n".join(history_lines).strip()

    plan_text = json.dumps(last_plan_json, ensure_ascii=False) if last_plan_json else ""
    eval_text = json.dumps(last_eval_json, ensure_ascii=False) if last_eval_json else ""
    err_text = exec_error or ""

    user = (
        "ユーザー指示:\n"
        f"{user_instruction}\n\n"
        "会話履歴(最新付近):\n"
        f"{history_text}\n\n"
        "直前の行動JSON:\n"
        f"{plan_text}\n\n"
        "直前の評価JSON:\n"
        f"{eval_text}\n\n"
        "実行エラー:\n"
        f"{err_text}\n\n"
        "次の計画に役立つ内省をJSONのみで出してください。"
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def reflect(
    *,
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    timeout_sec: int,
    max_output_tokens: int,
    temperature: float,
) -> ReflectionResult:
    resp = client.responses.create(
        model=model,
        input=messages,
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
    if not isinstance(obj, dict):
        raise ReflectorError("Reflection JSON must be an object.")
    return ReflectionResult(reflection_json=obj, raw_text=raw_text)


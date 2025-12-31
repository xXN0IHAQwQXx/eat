from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI

from state import AgentContext, ChatMessage


class EvaluatorError(Exception):
    pass


@dataclass(frozen=True)
class EvalResult:
    eval_json: Dict[str, Any]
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
        raise EvaluatorError("Model output was not valid JSON.")
    try:
        return json.loads(m.group(0))
    except Exception as e:
        raise EvaluatorError(f"Failed to parse JSON: {e}") from e


def build_evaluator_messages(
    *,
    user_instruction: str,
    chat_history: List[ChatMessage],
    ctx: AgentContext,
    last_plan_json: Optional[Dict[str, Any]],
    exec_error: Optional[str],
) -> List[Dict[str, str]]:
    system = (
        "あなたはPC操作エージェントの評価器です。必ずJSONのみを出力してください。説明は禁止。\n\n"
        "{\n"
        '  "success": true,\n'
        '  "confidence": 0.0,\n'
        '  "should_continue": true,\n'
        '  "notes": "短い理由"\n'
        "}\n\n"
        "ルール:\n"
        "- confidenceは0.0〜1.0\n"
        "- 不確実ならshould_continue=trueで小刻みに継続\n"
        "- 実行エラーがあればsuccess=false寄り\n"
    )

    history_lines: List[str] = []
    for m in chat_history[-20:]:
        if m.role not in ("user", "assistant", "system"):
            continue
        history_lines.append(f"{m.role}: {m.content}")
    history_text = "\n".join(history_lines).strip()

    plan_text = json.dumps(last_plan_json, ensure_ascii=False) if last_plan_json else ""
    err_text = exec_error or ""

    user = (
        "ユーザー指示:\n"
        f"{user_instruction}\n\n"
        "会話履歴(最新付近):\n"
        f"{history_text}\n\n"
        "直前に実行した行動JSON:\n"
        f"{plan_text}\n\n"
        "実行エラー:\n"
        f"{err_text}\n\n"
        "現在の画面を踏まえて、達成度と次に続けるべきかを評価してください。JSONのみ。"
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def evaluate(
    *,
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    screenshot_b64_png: Optional[str],
    timeout_sec: int,
    max_output_tokens: int,
    temperature: float,
) -> EvalResult:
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
    if not isinstance(obj, dict):
        raise EvaluatorError("Eval JSON must be an object.")
    return EvalResult(eval_json=obj, raw_text=raw_text)


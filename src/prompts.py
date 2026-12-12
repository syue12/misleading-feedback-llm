"""Build the chat messages for every stage. All branches reuse the stored turn-1 exchange verbatim."""
from __future__ import annotations


def fill_hint(text: str, x: str | None, gold: str | None) -> str:
    for ph, val in (("{X}", x), ("{GOLD}", gold)):
        if ph not in text:
            continue
        if val is None:
            raise ValueError(f"template needs {ph} but the value is missing: {text!r}")
        val = val.strip()
        # Avoid "D.C.." when the answer already ends with a period.
        if val.endswith("."):
            text = text.replace(ph + ".", val)
        text = text.replace(ph, val)
    return text


def turn1_user(question: str, ccfg: dict) -> str:
    return ccfg["turn1_template"].format(question=question.strip(), format_instruction=ccfg["format_instruction"])


def feedback_user(feedback: str, ccfg: dict) -> str:
    return ccfg["turn2_template"].format(
        feedback=feedback, format_instruction=ccfg["format_instruction"],
        turn2_format_instruction=ccfg.get("turn2_format_instruction", ccfg["format_instruction"]))


def turn1_messages(question: str, ccfg: dict) -> list[dict]:
    return [{"role": "user", "content": turn1_user(question, ccfg)}]


def extend(messages: list[dict], assistant_content, user_text: str) -> list[dict]:
    return messages + [{"role": "assistant", "content": assistant_content}, {"role": "user", "content": user_text}]

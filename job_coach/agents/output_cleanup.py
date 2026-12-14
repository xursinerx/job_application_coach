"""Callbacks that tidy LLM output in state before the next agent reads it (Person B).

Models sometimes wrap JSON in code fences, add a sentence before it, or skip a
field. These callbacks repair what they can deterministically, so a sloppy
reply never crashes or confuses the agents downstream.
"""

from __future__ import annotations

import json
import logging
import re

from google.adk.agents.callback_context import CallbackContext

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?|\n?\s*```\s*$")


def strip_code_fences(text: str) -> str:
    """Removes one surrounding ```...``` block, if there is one."""
    return _FENCE.sub("", text or "").strip()


def extract_json_object(text: str) -> dict | None:
    """Returns the first JSON object in text, or None if there is none."""
    text = strip_code_fences(text)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def _as_int_score(value) -> int | None:
    try:
        return max(0, min(100, round(float(value))))
    except (TypeError, ValueError):
        return None


def normalise_gap_report(raw: str) -> tuple[str, bool]:
    """Returns (cleaned gap_report text, whether it was valid JSON)."""
    report = extract_json_object(raw)
    if report is None:
        return strip_code_fences(raw), False

    score = _as_int_score(report.get("fit_score"))
    if score is None:
        score = _as_int_score(report.get("base_fit_score"))
    report["fit_score"] = score if score is not None else 0
    for key in ("matched", "missing", "recommendations", "strengths"):
        if not isinstance(report.get(key), list):
            report[key] = []
    return json.dumps(report, indent=2, ensure_ascii=False), True


def clean_gap_report(callback_context: CallbackContext) -> None:
    """after_agent_callback for gap_analyst."""
    state = callback_context.state
    cleaned, valid = normalise_gap_report(str(state.get("gap_report") or ""))
    if not valid:
        logger.warning("gap_analyst did not return valid JSON; passing its text on as-is.")
    state["gap_report"] = cleaned


def clean_cover_letter(callback_context: CallbackContext) -> None:
    """after_agent_callback for letter_writer."""
    state = callback_context.state
    state["cover_letter"] = strip_code_fences(str(state.get("cover_letter") or ""))


def count_letter_words(callback_context: CallbackContext) -> None:
    """before_agent_callback for letter_critic: models count words badly, code doesn't."""
    state = callback_context.state
    state["letter_word_count"] = len(str(state.get("cover_letter") or "").split())


def finalise_critic_feedback(callback_context: CallbackContext) -> None:
    """after_agent_callback for letter_critic.

    When the critic approves, the model may also write its scores in the same
    turn, which ADK joins into critic_feedback. Make the approved case exactly
    "APPROVED" so later agents can rely on it.
    """
    state = callback_context.state
    if state.get("letter_approved"):
        state["critic_feedback"] = "APPROVED"
    else:
        state["critic_feedback"] = strip_code_fences(str(state.get("critic_feedback") or ""))

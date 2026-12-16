"""Callbacks that clean up agent output in state before the next agent reads it."""

import json
import logging
import re

from google.adk.agents.callback_context import CallbackContext

logger = logging.getLogger(__name__)

FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?|\n?\s*```\s*$")


def strip_code_fences(text: str) -> str:
    return FENCE.sub("", text or "").strip()


def extract_json_object(text: str) -> dict | None:
    text = strip_code_fences(text)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass
    # the model sometimes adds a sentence before or after the JSON
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def to_score(value) -> int | None:
    try:
        return max(0, min(100, round(float(value))))
    except (TypeError, ValueError):
        return None


def normalise_gap_report(raw: str) -> tuple[str, bool]:
    """Returns the cleaned gap report and whether it was valid JSON."""
    report = extract_json_object(raw)
    if report is None:
        return strip_code_fences(raw), False

    score = to_score(report.get("fit_score"))
    if score is None:
        score = to_score(report.get("base_fit_score"))
    report["fit_score"] = score if score is not None else 0
    for key in ("matched", "missing", "recommendations", "strengths"):
        if not isinstance(report.get(key), list):
            report[key] = []
    return json.dumps(report, indent=2, ensure_ascii=False), True


def clean_gap_report(callback_context: CallbackContext) -> None:
    state = callback_context.state
    cleaned, valid = normalise_gap_report(str(state.get("gap_report") or ""))
    if not valid:
        logger.warning("gap_analyst did not return valid JSON")
    state["gap_report"] = cleaned


CV_PROFILE_LISTS = ("skills", "experience", "education", "projects", "languages")
JOB_REQUIREMENT_LISTS = ("must_have", "nice_to_have", "responsibilities")


def normalise_json_state(raw: str, list_fields: tuple[str, ...]) -> tuple[str, bool]:
    """Returns the cleaned JSON text and whether it was valid JSON."""
    data = extract_json_object(raw)
    if data is None:
        return strip_code_fences(raw), False
    if "error" in data:
        return json.dumps({"error": str(data["error"])}, ensure_ascii=False), True
    for key in list_fields:
        if not isinstance(data.get(key), list):
            data[key] = []
    return json.dumps(data, indent=2, ensure_ascii=False), True


def merge_languages_into_skills(profile_json: str) -> str:
    profile = extract_json_object(profile_json)
    if profile is None or "error" in profile:
        return profile_json
    skills = [str(s) for s in profile["skills"]]
    known = {s.lower() for s in skills}
    skills += [str(lang) for lang in profile["languages"] if str(lang).lower() not in known]
    profile["skills"] = skills
    return json.dumps(profile, indent=2, ensure_ascii=False)


def clean_cv_profile(callback_context: CallbackContext) -> None:
    state = callback_context.state
    cleaned, valid = normalise_json_state(str(state.get("cv_profile") or ""), CV_PROFILE_LISTS)
    if not valid:
        logger.warning("cv_parser did not return valid JSON")
    state["cv_profile"] = merge_languages_into_skills(cleaned) if valid else cleaned


def clean_job_requirements(callback_context: CallbackContext) -> None:
    state = callback_context.state
    cleaned, valid = normalise_json_state(str(state.get("job_requirements") or ""), JOB_REQUIREMENT_LISTS)
    if not valid:
        logger.warning("job_analyzer did not return valid JSON")
    state["job_requirements"] = cleaned


def clean_cover_letter(callback_context: CallbackContext) -> None:
    state = callback_context.state
    state["cover_letter"] = strip_code_fences(str(state.get("cover_letter") or ""))


def clean_interview_questions(callback_context: CallbackContext) -> None:
    state = callback_context.state
    state["interview_questions"] = strip_code_fences(str(state.get("interview_questions") or ""))


def count_letter_words(callback_context: CallbackContext) -> None:
    # the model is bad at counting words, so give the critic the real count
    state = callback_context.state
    state["letter_word_count"] = len(str(state.get("cover_letter") or "").split())


def finalise_critic_feedback(callback_context: CallbackContext) -> None:
    state = callback_context.state
    if state.get("letter_approved"):
        # the critic sometimes writes its scores in the same turn as the tool call
        state["critic_feedback"] = "APPROVED"
    else:
        state["critic_feedback"] = strip_code_fences(str(state.get("critic_feedback") or ""))

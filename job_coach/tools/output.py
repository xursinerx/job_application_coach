"""Tool: save the final application pack as a Markdown file in output/."""

import re
from datetime import datetime

from google.adk.tools.tool_context import ToolContext

from ..config import OUTPUT_DIR

NOT_APPROVED_NOTE = (
    "> The critic did not approve this letter within the revision limit. "
    "This is the last draft; read the critic's notes below before sending it."
)


def _safe_stem(filename: str) -> str:
    stem = filename.strip().replace("\\", "/").split("/")[-1]
    stem = re.sub(r"\.(md|markdown|txt)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem[:80] or "application_pack"


def assemble_report(content: str, state) -> str:
    """Appends the cover letter and interview questions from state to the agent's sections."""
    parts = [content.strip()]

    letter = str(state.get("cover_letter") or "").strip()
    if letter:
        section = ["## Cover letter"]
        if not state.get("letter_approved"):
            section.append(NOT_APPROVED_NOTE)
        section.append(letter)
        feedback = str(state.get("critic_feedback") or "").strip()
        if not state.get("letter_approved") and feedback:
            section.append("**Critic's last notes**\n\n" + feedback)
        parts.append("\n\n".join(section))

    questions = str(state.get("interview_questions") or "").strip()
    if questions:
        parts.append("## Likely interview questions\n\n" + questions)

    return "\n\n".join(parts) + "\n"


def save_report(filename: str, content: str, tool_context: ToolContext | None = None) -> dict:
    """Saves the finished application pack as a Markdown file.

    Call this once, at the end. Pass only the sections you wrote (title,
    summary, match report): the cover letter and the interview questions
    are added to the file automatically.

    Args:
        filename: Short descriptive name, e.g. "jane_doe_ml_engineer". Folders and
            unsafe characters are removed; a timestamp and ".md" are added.
        content: Your sections of the report in Markdown.

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "report_path"; on error, "error_message".
    """
    if not content or not content.strip():
        return {"status": "error", "error_message": "The report content is empty."}

    if tool_context is not None:
        content = assemble_report(content, tool_context.state)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{_safe_stem(filename)}_{timestamp}.md"
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return {"status": "error", "error_message": f"Could not save the report: {exc}"}

    if tool_context is not None:
        tool_context.state["report_path"] = str(path)
    return {"status": "success", "report_path": str(path)}

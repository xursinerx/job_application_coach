"""Tool: save the final application pack as a Markdown file in output/."""

import re
import unicodedata
from datetime import datetime

from google.adk.tools.tool_context import ToolContext

from ..config import OUTPUT_DIR

NOT_APPROVED_NOTE = (
    "> The critic did not approve this letter within the revision limit. "
    "This is the last draft; read the critic's notes below before sending it."
)

LETTER_HEADING = re.compile(r"^(#{1,6})\s*cover letter", re.IGNORECASE | re.MULTILINE)
# a heading that is about the questions ("## Top 10 interview questions",
# "## Interview questions and answers"), not one that only mentions them after
# four or more words ("### How to prepare for interview questions on SQL")
QUESTIONS_HEADING = re.compile(r"^(#{1,6})[ \t]*(?:\S+[ \t]+){0,3}interview questions\b", re.IGNORECASE | re.MULTILINE)
ANY_HEADING = re.compile(r"^(#{1,6})\s", re.MULTILINE)


def _safe_stem(filename: str) -> str:
    stem = filename.strip().replace("\\", "/").split("/")[-1]
    stem = re.sub(r"\.(md|markdown|txt)$", "", stem, flags=re.IGNORECASE)
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem[:80] or "application_pack"


def _remove_section(content: str, heading: re.Pattern) -> str:
    """Cuts every section under a matching heading, up to the next heading of the same or higher level."""
    while match := heading.search(content):
        level = len(match.group(1))
        end = len(content)
        for nxt in ANY_HEADING.finditer(content, match.end()):
            if len(nxt.group(1)) <= level:
                end = nxt.start()
                break
        content = content[: match.start()] + content[end:]
    return content


def assemble_report(content: str, state) -> str:
    """Replaces any cover letter or interview questions the model wrote with the ones from state."""
    content = _remove_section(_remove_section(content, LETTER_HEADING), QUESTIONS_HEADING).strip()
    parts = [content]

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


def write_report(filename: str, content: str) -> dict:
    if not content or not content.strip():
        return {"status": "error", "error_message": "The report content is empty."}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"{_safe_stem(filename)}_{timestamp}.md"
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return {"status": "error", "error_message": f"Could not save the report: {exc}"}
    return {"status": "success", "report_path": str(path)}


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
    if tool_context is not None and content and content.strip():
        content = assemble_report(content, tool_context.state)

    result = write_report(filename, content)
    if tool_context is not None and result["status"] == "success":
        tool_context.state["report_path"] = result["report_path"]
    return result

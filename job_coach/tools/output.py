"""Tool: save the final application pack as a Markdown file in output/."""

import re
from datetime import datetime

from ..config import OUTPUT_DIR


def _safe_stem(filename: str) -> str:
    stem = filename.strip().replace("\\", "/").split("/")[-1]
    stem = re.sub(r"\.(md|markdown|txt)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem[:80] or "application_pack"


def save_report(filename: str, content: str) -> dict:
    """Saves the finished application pack as a Markdown file.

    Call this once, at the end, with the complete report.

    Args:
        filename: Short descriptive name, e.g. "jane_doe_ml_engineer". Folders and
            unsafe characters are removed; a timestamp and ".md" are added.
        content: The full report in Markdown.

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "report_path"; on error, "error_message".
    """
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

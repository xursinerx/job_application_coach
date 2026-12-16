"""Report writer agent: writes the match report and saves the full application pack."""

import re

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from ..config import MODEL
from ..tools.output import assemble_report, save_report, write_report
from .output_cleanup import extract_json_object, strip_code_fences

INSTRUCTION = """You assemble the final application pack for a job seeker.

CANDIDATE PROFILE (JSON):
{cv_profile}

JOB REQUIREMENTS (JSON):
{job_requirements}

GAP REPORT (JSON):
{gap_report}

Prepare these sections in Markdown, using only facts from the data above. Do not write them in your
reply; put them straight into the save_report call described below. Refer to the candidate by name
or as "the candidate", never as he or she.

# Application pack: <job title> at <company>
**Candidate:** <name>

## Summary
Two or three sentences: how well the candidate fits, their strongest selling point, and the most
important thing to work on before applying.

## Match report
**Fit score: <fit_score>/100.** <score_rationale>

### Matched skills
<bullet list of matched skills>

### Missing skills and how to close them
<table with columns Skill | Priority | How to close the gap; must-have skills first;
 write "None" instead of the table if nothing is missing>

### Strengths
<bullet list of strengths>

Call save_report once, right away:
- filename: "<candidate name>_<job title>", lower case, words joined with underscores.
- content: the sections above. Do NOT write the cover letter or the interview questions;
  save_report adds them to the file itself.

After the tool returns, reply in one or two lines: the saved report_path and the fit score.
If save_report returns an error, reply with its error_message.
"""


MATCH_REPORT_HEADING = re.compile(r"^#{1,4}\s*match report", re.IGNORECASE | re.MULTILINE)


def _message(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


def _fallback_filename(state) -> str:
    profile = extract_json_object(str(state.get("cv_profile") or "")) or {}
    job = extract_json_object(str(state.get("job_requirements") or "")) or {}
    return f"{profile.get('name', '')}_{job.get('title', '')}"


def save_if_tool_skipped(callback_context: CallbackContext) -> types.Content | None:
    """Saves the reply as the report if the model wrote the sections instead of calling save_report."""
    state = callback_context.state
    if state.get("report_path"):
        return None
    reply = strip_code_fences(str(state.get("report_reply") or ""))
    if MATCH_REPORT_HEADING.search(reply):
        result = write_report(_fallback_filename(state), assemble_report(reply, state))
        if result["status"] == "success":
            state["report_path"] = result["report_path"]
            return _message(f"Saved the report to {result['report_path']}.")
    return _message("No report file was saved. Please run the coach again.")


def build_report_writer() -> LlmAgent:
    return LlmAgent(
        name="report_writer",
        model=MODEL,
        description="Writes the match report and saves it with the cover letter and interview questions as one Markdown file.",
        instruction=INSTRUCTION,
        tools=[save_report],
        output_key="report_reply",
        include_contents="none",
        after_agent_callback=save_if_tool_skipped,
    )

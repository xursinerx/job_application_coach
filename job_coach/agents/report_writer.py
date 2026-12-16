"""Report writer agent: writes the match report and saves the full application pack."""

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from ..config import MODEL
from ..tools.output import save_report
from .intake_stage import stop_if_intake_failed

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


def prepare_report(callback_context: CallbackContext) -> types.Content | None:
    callback_context.state["report_path"] = ""
    return stop_if_intake_failed(callback_context)


def build_report_writer() -> LlmAgent:
    return LlmAgent(
        name="report_writer",
        model=MODEL,
        description="Writes the match report and saves it with the cover letter and interview questions as one Markdown file.",
        instruction=INSTRUCTION,
        tools=[save_report],
        include_contents="none",
        before_agent_callback=prepare_report,
    )

"""Entry point that `adk web` and `adk run` load: it must define `root_agent`.

TEMPORARY (Day 1): a single agent with Person A's tools, used to check the
setup and try the tools by hand. On Day 3 this is replaced by the real
coach_pipeline (SequentialAgent) described in the project plan.
"""

from google.adk.agents import LlmAgent

from .config import MODEL
from .tools import fetch_job_posting, read_cv, save_report

root_agent = LlmAgent(
    name="tool_check",
    model=MODEL,
    description="Temporary agent for trying the CV, job posting and report tools.",
    instruction=(
        "You help test the tools of a job application coach. "
        "When the user gives a CV file path or file name, call read_cv and summarise the CV in 5 bullets. "
        "When the user gives a job posting URL, call fetch_job_posting and list the main requirements. "
        "When the user asks to save something, call save_report and give back the saved path. "
        "If a tool returns status 'error', show the error_message to the user."
    ),
    tools=[read_cv, fetch_job_posting, save_report],
)

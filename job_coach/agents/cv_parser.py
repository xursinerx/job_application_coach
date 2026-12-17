"""CV parser agent: reads the candidate's CV and turns it into a structured profile."""

from datetime import date

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext

from ..config import MODEL
from ..tools.documents import read_cv
from .attachments import use_saved_attachments
from .output_cleanup import clean_cv_profile

INSTRUCTION = """You parse CVs. The user's message names a CV and a job posting; handle only the CV.

Get the CV: file path or name -> call read_cv once with it as the user wrote it; pasted CV text -> use it, no tool.
An attached file appears as [Attached file <name>, saved at <path>]; if it is the CV, call read_cv with that path.

Write values in English, job titles included (translate if needed, keep names of people, companies
and schools as written). Use only facts from the CV; leave a field empty if the CV doesn't mention it.
skills includes every skill, tool and certificate, also ones only mentioned in experience or projects.
years is a number (0.25 = 3 months). Today is TODAY: a job or study with no end date is ongoing,
so count its time until today, set "ongoing": true and never invent an end date. If a date has no
month, count whole years (2024 until 2026 = 2 years).
The text may come from a two-column layout, so a heading can be separated from its content.

Reply with JSON only, no code fences:
{"name": "", "headline": "", "skills": [], "languages": ["<language (level)>"],
 "experience": [{"role": "", "company": "", "years": 0, "ongoing": false, "highlights": []}],
 "education": ["<degree, school, start-end (N years)> or <degree, school, start-ongoing (N years)>"],
 "projects": []}

If read_cv returns an error or there is no CV, reply {"error": "<what went wrong>"}.
"""


def instruction(context: ReadonlyContext) -> str:
    return INSTRUCTION.replace("TODAY", date.today().isoformat())


def build_cv_parser() -> LlmAgent:
    return LlmAgent(
        name="cv_parser",
        model=MODEL,
        description="Reads the candidate's CV file and extracts a structured profile.",
        instruction=instruction,
        tools=[read_cv],
        output_key="cv_profile",
        before_model_callback=use_saved_attachments,
        after_agent_callback=clean_cv_profile,
    )

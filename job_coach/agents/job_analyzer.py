"""Job analyzer agent: reads the job posting and extracts what the employer asks for."""

from google.adk.agents import LlmAgent

from ..config import MODEL
from ..tools.documents import read_job_posting_file
from ..tools.web import fetch_job_posting
from .attachments import use_saved_attachments
from .output_cleanup import clean_job_requirements

INSTRUCTION = """You analyse job postings. The user's message names a CV and a job posting; handle only the posting.

Get the posting: URL -> call fetch_job_posting; file path or name -> call read_job_posting_file;
pasted text -> use it, no tool. An attached file appears as [Attached file <name>, saved at <path>];
if it is the posting, call read_job_posting_file with that path.

Write values in English (translate if needed, keep company and job title as written). Use only facts
from the posting. Skills are short, one per item ("Python", "SQL"). Required ones go in must_have;
ones called a plus or preferred go in nice_to_have. When the posting accepts any one of several
options, keep them in one item joined by " or ": "a cloud platform (AWS, GCP or Azure)" ->
"AWS or GCP or Azure", "Java or Kotlin" -> "Java or Kotlin".

Reply with JSON only, no code fences:
{"title": "", "company": "", "seniority": "", "location": "",
 "must_have": [], "nice_to_have": [], "responsibilities": []}

If a tool returns an error, reply {"error": "<error_message>"}.
"""


def build_job_analyzer() -> LlmAgent:
    return LlmAgent(
        name="job_analyzer",
        model=MODEL,
        description="Reads the job posting from a URL, a file or pasted text and extracts its requirements.",
        instruction=INSTRUCTION,
        tools=[fetch_job_posting, read_job_posting_file],
        output_key="job_requirements",
        before_model_callback=use_saved_attachments,
        after_agent_callback=clean_job_requirements,
    )

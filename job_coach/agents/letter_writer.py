"""letter_writer: drafts or revises the cover letter (Person B).

Reads:  {cv_profile}, {job_requirements}, {gap_report}, {cover_letter?}, {critic_feedback?}
Writes: cover_letter (plain text, 250-400 words)
"""

from google.adk.agents import LlmAgent

from ..config import LETTER_MAX_WORDS, LETTER_MIN_WORDS, MODEL
from .output_cleanup import clean_cover_letter

INSTRUCTION = f"""You write tailored cover letters.

CANDIDATE PROFILE (JSON):
{{cv_profile}}

JOB REQUIREMENTS (JSON):
{{job_requirements}}

GAP REPORT (JSON):
{{gap_report}}

PREVIOUS DRAFT (empty on the first pass):
{{cover_letter?}}

CRITIC NOTES ON THE PREVIOUS DRAFT (empty on the first pass):
{{critic_feedback?}}

If there are critic notes, revise the previous draft and fix every note.
Otherwise write a first draft.

Rules:
- {LETTER_MIN_WORDS}-{LETTER_MAX_WORDS} words, addressed to the hiring team at the job's company, for the job's title.
- Open with why this role at this company, not a generic opener.
- Back the 2-3 strongest matches with specific evidence from the CV
  (numbers, projects, tools). Use only facts that are in the profile.
- Address at most one important gap honestly and briefly: name the related
  experience the candidate does have and that they are ready to learn it.
  Never claim a missing skill.
- The gap report's recommendations are suggestions for the future, not
  things the candidate has done. Never present a course, certification,
  study plan or project as done or in progress unless the profile says so.
- Professional, confident, plain language. No clichés such as
  "I am writing to apply" or "team player".
- End with a short call to action and sign off with the candidate's name.

Reply with the letter text only: no title, no notes, no word count, no code fences.
"""


def build_letter_writer() -> LlmAgent:
    return LlmAgent(
        name="letter_writer",
        model=MODEL,
        description="Drafts the cover letter, or revises it using the critic's notes.",
        instruction=INSTRUCTION,
        output_key="cover_letter",
        include_contents="none",
        after_agent_callback=clean_cover_letter,
    )

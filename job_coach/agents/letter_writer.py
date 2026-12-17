"""Letter writer agent: writes the first draft or revises it using the critic notes."""

from google.adk.agents import LlmAgent

from ..config import LETTER_MAX_WORDS, LETTER_MIN_WORDS, MODEL, STOCK_PHRASES
from .output_cleanup import clean_cover_letter

BANNED = ", ".join(f'"{p}"' for p in STOCK_PHRASES)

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
Do not bring back a phrase the critic quoted, or a close variant of it.
Otherwise write a first draft.

Rules:
- {LETTER_MIN_WORDS}-{LETTER_MAX_WORDS} words (aim for about {(LETTER_MIN_WORDS + LETTER_MAX_WORDS) // 2}), addressed to the hiring team at the job's company, for the job's title.
- Open with why this role at this company, not a generic opener.
- Back the 2-3 strongest matches with specific evidence from the CV
  (numbers, projects, tools). Use only facts that are in the profile.
- Keep every fact exactly as strong as the profile states it:
  - the same verb for what the candidate did ("wrote SQL queries on" is not
    "managed", "built" is not "led");
  - the same language level ("good" Swedish is not "fluent");
  - education as written: a degree still in progress is "currently studying
    for", never finished, and gets an expected year only if the profile gives one.
- Address at most one important gap honestly and briefly: name the related
  experience the candidate does have and that they are ready to learn it.
  Never claim a missing skill.
- The gap report's recommendations are suggestions for the future, not
  things the candidate has done. Never present a course, certification,
  study plan or project as done or in progress unless the profile says so.
- Professional, confident, plain language. Never use these stock phrases,
  in any letter case (code checks for them): {BANNED}.
  Instead of a stock phrase, state the concrete fact: not "I am eager to
  learn Kubernetes" but what the candidate has already done that is closest.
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

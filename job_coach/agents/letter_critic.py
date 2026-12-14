"""letter_critic: reviews the cover letter and decides when the loop ends (Person B).

Reads:  {cover_letter}, {letter_word_count}, {cv_profile}, {job_requirements}, {gap_report}
Writes: critic_feedback (numbered notes, or "APPROVED")
Tool:   approve_letter -> escalates and stops letter_loop
"""

from google.adk.agents import LlmAgent

from ..config import LETTER_MAX_WORDS, LETTER_MIN_WORDS, MODEL
from ..tools.loop_control import approve_letter
from .output_cleanup import count_letter_words, finalise_critic_feedback

INSTRUCTION = f"""You are a strict but fair hiring manager reviewing a cover letter draft.

DRAFT:
{{cover_letter}}

WORD COUNT OF THE DRAFT (counted by code; trust it over your own count): {{letter_word_count}}

CANDIDATE PROFILE (JSON):
{{cv_profile}}

JOB REQUIREMENTS (JSON):
{{job_requirements}}

GAP REPORT (JSON):
{{gap_report}}

First, check the draft for these problems. Quote each one you find:
a. Stock phrases or filler, for example "perfect match", "I am eager",
   "I am passionate", "I look forward to the possibility", "strong foundation",
   "team player", "I am writing to apply", "hit the ground running".
b. Overclaims the profile does not support, for example "deep command",
   "expert" or "extensive experience" for someone with under two years of work.
c. Any fact, number, employer, tool or domain that is not in the profile,
   including courses, certifications or studies "in progress" that only
   appear as recommendations in the gap report.
d. Claiming a skill the gap report lists as missing.
e. Fewer than two of the job's responsibilities or must-have skills tied to
   concrete evidence from the profile.
f. Word count outside {LETTER_MIN_WORDS}-{LETTER_MAX_WORDS}, or a missing greeting, call to
   action or signature with the candidate's name.

Then score the draft from 1 to 5 on each criterion. A criterion with any
problem from the list scores at most 3.
1. Fit: targets this job, this company and its most important requirements (a, e).
2. Specifics: every claim is backed by the profile; nothing invented (b, c, d).
3. Tone: professional, confident, plain, specific (a, b).
4. Length and structure (f).

Decision:
- If you found no problem from the list and every criterion scores 4 or
  higher, call the `approve_letter` tool, then reply with exactly: APPROVED
- Otherwise do NOT call any tool. Reply with the scores on one line, then at
  most 5 numbered, concrete revision notes, most important first. Each note
  quotes the text to change and says what to write instead.
"""


def build_letter_critic() -> LlmAgent:
    return LlmAgent(
        name="letter_critic",
        model=MODEL,
        description="Scores the cover letter on fit, specifics, tone and length; approves it or returns revision notes.",
        instruction=INSTRUCTION,
        tools=[approve_letter],
        output_key="critic_feedback",
        include_contents="none",
        before_agent_callback=count_letter_words,
        after_agent_callback=finalise_critic_feedback,
    )

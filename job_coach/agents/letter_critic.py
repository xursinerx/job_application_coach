"""Letter critic agent: reviews the draft and calls approve_letter when it is good enough."""

from google.adk.agents import LlmAgent

from ..config import LETTER_MAX_WORDS, LETTER_MIN_WORDS, MODEL, STOCK_PHRASES
from ..tools.loop_control import approve_letter
from .output_cleanup import check_letter, finalise_critic_feedback

BANNED = ", ".join(f'"{p}"' for p in STOCK_PHRASES)

INSTRUCTION = f"""You are a strict but fair hiring manager reviewing a cover letter draft.

DRAFT:
{{cover_letter}}

WORD COUNT OF THE DRAFT (counted by code; trust it over your own count): {{letter_word_count}}

STOCK PHRASES IN THE DRAFT (found by code): {{letter_stock_phrases}}

NUMBERS IN THE DRAFT THAT ARE NOT IN THE PROFILE (found by code): {{letter_unsupported_numbers}}

CANDIDATE PROFILE (JSON):
{{cv_profile}}

JOB REQUIREMENTS (JSON):
{{job_requirements}}

GAP REPORT (JSON):
{{gap_report}}

First, check the draft for these problems. Quote each one you find:
a. Stock phrases: every phrase code found above. Also any other empty filler
   of the same kind. Plain, specific wording is not a stock phrase: do not
   flag a sentence just because it is simple.
b. Overclaims the profile does not support, for example "deep command",
   "expert" or "extensive experience" for someone with under two years of work.
c. Any fact, number, employer, tool or domain that is not in the profile,
   including courses, certifications or studies "in progress" that only
   appear as recommendations in the gap report. Each number code found above
   is a problem unless the profile states it in other words. A number marked
   "only in the job posting" is fine in a sentence about the job, and a
   problem in a claim about the candidate.
d. Claiming a skill the gap report lists as missing.
e. Fewer than two of the job's responsibilities or must-have skills tied to
   concrete evidence from the profile, when the profile has that evidence.
   If the profile simply does not have the skills, that is a gap in the
   candidate, not a problem with the letter: do not flag it.
f. Word count outside {LETTER_MIN_WORDS}-{LETTER_MAX_WORDS}, or a missing greeting, call to
   action or signature with the candidate's name.
g. A fact stated more strongly than the profile states it. Go through the
   draft sentence by sentence and compare with the profile: the verb for what
   the candidate did ("managed" or "led" where the profile says "wrote" or
   "built"), language levels ("fluent" where the profile says "good"), dates,
   and whether a degree is finished (an expected year the profile does not give
   is a problem).

Only report problems you can quote from the draft or point to in the data.

Then score the draft from 1 to 5 on each criterion. A criterion with any
problem from the list scores at most 3.
1. Fit: targets this job, this company and its most important requirements (a, e).
2. Specifics: every claim is backed by the profile; nothing invented (b, c, d, g).
3. Tone: professional, confident, plain, specific (a, b).
4. Length and structure (f).

Decision:
- If you found no problem from the list and every criterion scores 4 or
  higher, call the `approve_letter` tool, then reply with exactly: APPROVED.
  Ideas that would make a good letter even better are not problems: do not
  hold back approval for them.
- Otherwise do NOT call any tool. Reply with the scores on one line, then at
  most 5 numbered, concrete revision notes, most important first. Each note
  quotes the text to change and says what to write instead. Your suggested
  wording must not use any of these stock phrases: {BANNED}.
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
        before_agent_callback=check_letter,
        after_agent_callback=finalise_critic_feedback,
    )

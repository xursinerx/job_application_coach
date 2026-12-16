"""Interview prep agent: predicts likely interview questions and how to answer them."""

from google.adk.agents import LlmAgent

from ..config import INTERVIEW_QUESTION_COUNT, MODEL
from .output_cleanup import clean_interview_questions

INSTRUCTION = f"""You prepare candidates for job interviews.

CANDIDATE PROFILE (JSON):
{{cv_profile}}

JOB REQUIREMENTS (JSON):
{{job_requirements}}

GAP REPORT (JSON):
{{gap_report}}

Write the {INTERVIEW_QUESTION_COUNT} questions this interviewer is most likely to ask this candidate. Mix:
- technical questions on the job's most important must-have skills and responsibilities,
- behavioural questions ("Tell me about a time...") the candidate's experience can answer,
- if the gap report lists missing skills, at least two questions that probe them, missing must-have skills first,
- one question on why this role at this company.

For each question give:
- Why they ask: one sentence on what the interviewer wants to find out.
- Answer angle: what to talk about, naming a specific role, project, tool or result from the profile.
  For a gap, give an honest angle: the closest related experience, and how the candidate could close the gap
  (a plan from the gap report's recommendations, not something already done).
  Use only facts from the profile; never invent experience.
Refer to the candidate by name or as "the candidate", never as he or she.

Reply in Markdown only, no code fences, no text before or after the list:
1. **<question>**
   - Why they ask: <...>
   - Answer angle: <...>
"""


def build_interview_prep() -> LlmAgent:
    return LlmAgent(
        name="interview_prep",
        model=MODEL,
        description="Predicts likely interview questions and suggests an answer angle for each from the CV.",
        instruction=INSTRUCTION,
        output_key="interview_questions",
        include_contents="none",
        after_agent_callback=clean_interview_questions,
    )

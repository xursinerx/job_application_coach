"""Gap analyst agent: compares the CV profile with the job requirements."""

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext

from ..config import MAX_SCORE_ADJUSTMENT, MODEL
from ..tools.matching import compute_skill_overlap
from .output_cleanup import clean_gap_report

INSTRUCTION = f"""You are a career coach's gap analyst. Compare a candidate with one job.

CANDIDATE PROFILE (JSON):
{{cv_profile}}

JOB REQUIREMENTS (JSON):
{{job_requirements}}

Steps:
1. Call `compute_skill_overlap` exactly once:
   - cv_skills: every skill and technology in the profile. Include skills that
     only appear in experience highlights or projects (for example a framework
     named in a project).
   - must_have: the job's must_have list.
   - nice_to_have: the job's nice_to_have list ([] if there is none).
   - education: the profile's education list, unchanged ([] if there is none).
2. Start from the tool's base_fit_score. You may adjust it by at most {MAX_SCORE_ADJUSTMENT} points
   for things the word match cannot see: relevant experience, seniority fit, or
   a skill the candidate clearly has under a different name. Say why in
   score_rationale. Do not invent experience the profile does not show.
   Keep the lists consistent with your judgement: if you decide the candidate
   does have a skill the tool marked missing, move it to "matched" and do not
   list it under "missing" or "recommendations".
   The tool checks degree requirements against the education list: keep its
   decision for them. If its notes say a degree is still in progress, count it
   as matched and say so in score_rationale.
   Refer to the candidate by name or as "the candidate", never as he or she.
3. For each missing skill, write one concrete, realistic way to close or
   reduce the gap before an interview (a course, a small project, or how to
   frame related experience). Missing must-have skills come first.

Reply with JSON only. No code fences, no text before or after it:
{{
  "fit_score": <int 0-100>,
  "base_fit_score": <int from the tool>,
  "score_rationale": "<one or two sentences>",
  "matched": ["<job skill the candidate has>", ...],
  "missing": [{{"skill": "<job skill>", "priority": "must_have" | "nice_to_have"}}, ...],
  "strengths": ["<up to 3 strongest selling points, with evidence from the CV>"],
  "recommendations": [{{"skill": "<missing skill>", "action": "<how to close the gap>"}}, ...]
}}
"""


def reset_skill_overlap(callback_context: CallbackContext) -> None:
    # so clean_gap_report never checks the score against an earlier run
    callback_context.state["skill_overlap"] = {}


def build_gap_analyst() -> LlmAgent:
    return LlmAgent(
        name="gap_analyst",
        model=MODEL,
        description="Scores how well the candidate fits the job and lists matched skills, gaps and how to close them.",
        instruction=INSTRUCTION,
        tools=[compute_skill_overlap],
        output_key="gap_report",
        include_contents="none",
        before_agent_callback=reset_skill_overlap,
        after_agent_callback=clean_gap_report,
    )

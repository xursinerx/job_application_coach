"""Workflow agents for the writing stage (Person B).

letter_loop   (LoopAgent, max 3): letter_writer -> letter_critic, until approve_letter escalates
writing_stage (ParallelAgent):     letter_loop alongside interview_prep (Person A)
"""

from __future__ import annotations

from google.adk.agents import BaseAgent, LoopAgent, ParallelAgent
from google.adk.agents.callback_context import CallbackContext

from ..config import LETTER_MAX_ITERATIONS
from .letter_critic import build_letter_critic
from .letter_writer import build_letter_writer


def _reset_letter_state(callback_context: CallbackContext) -> None:
    """Start each run with a fresh letter, even when adk web reuses the session."""
    state = callback_context.state
    state["cover_letter"] = ""
    state["critic_feedback"] = ""
    state["letter_approved"] = False


def build_letter_loop() -> LoopAgent:
    return LoopAgent(
        name="letter_loop",
        description="Rewrites the cover letter until the critic approves it, at most "
        f"{LETTER_MAX_ITERATIONS} rounds.",
        sub_agents=[build_letter_writer(), build_letter_critic()],
        max_iterations=LETTER_MAX_ITERATIONS,
        before_agent_callback=_reset_letter_state,
    )


def build_writing_stage(interview_prep: BaseAgent | None = None) -> ParallelAgent:
    """Runs the letter loop and interview prep at the same time.

    Pass Person A's interview_prep agent once it exists. Without it the stage
    holds only the letter loop (cut-list item 2 in the plan).
    """
    sub_agents: list[BaseAgent] = [build_letter_loop()]
    if interview_prep is not None:
        sub_agents.append(interview_prep)
    return ParallelAgent(
        name="writing_stage",
        description="Writes the cover letter and the interview questions in parallel.",
        sub_agents=sub_agents,
    )

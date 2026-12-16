"""Writing stage: the cover letter loop, run in parallel with interview prep."""

from google.adk.agents import BaseAgent, LoopAgent, ParallelAgent
from google.adk.agents.callback_context import CallbackContext

from ..config import LETTER_MAX_ITERATIONS
from .intake_stage import stop_if_intake_failed
from .letter_critic import build_letter_critic
from .letter_writer import build_letter_writer


def reset_letter_state(callback_context: CallbackContext) -> None:
    # adk web reuses the session between runs, so clear the old letter first
    state = callback_context.state
    state["cover_letter"] = ""
    state["critic_feedback"] = ""
    state["letter_approved"] = False


def build_letter_loop() -> LoopAgent:
    return LoopAgent(
        name="letter_loop",
        description="Rewrites the cover letter until the critic approves it.",
        sub_agents=[build_letter_writer(), build_letter_critic()],
        max_iterations=LETTER_MAX_ITERATIONS,
        before_agent_callback=reset_letter_state,
    )


def build_writing_stage(interview_prep: BaseAgent | None = None) -> ParallelAgent:
    sub_agents = [build_letter_loop()]
    if interview_prep is not None:
        sub_agents.append(interview_prep)
    return ParallelAgent(
        name="writing_stage",
        description="Writes the cover letter and the interview questions in parallel.",
        sub_agents=sub_agents,
        before_agent_callback=stop_if_intake_failed,
    )

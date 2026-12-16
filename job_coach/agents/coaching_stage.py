"""Coaching stage: everything after intake, skipped as a whole if intake failed."""

from google.adk.agents import BaseAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from .intake_stage import stop_if_intake_failed

STAGE_KEYS = ("gap_report", "interview_questions", "report_path", "report_reply")


def start_coaching(callback_context: CallbackContext) -> types.Content | None:
    for key in STAGE_KEYS:
        callback_context.state[key] = ""
    return stop_if_intake_failed(callback_context)


def build_coaching_stage(sub_agents: list[BaseAgent]) -> SequentialAgent:
    return SequentialAgent(
        name="coaching_stage",
        description="Analyses the gap, writes the letter and interview questions, and saves the report.",
        sub_agents=sub_agents,
        before_agent_callback=start_coaching,
    )

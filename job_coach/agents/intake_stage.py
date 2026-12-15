"""Intake stage: parses the CV and analyses the job posting in parallel."""

from google.adk.agents import ParallelAgent

from .cv_parser import build_cv_parser
from .job_analyzer import build_job_analyzer


def build_intake_stage() -> ParallelAgent:
    return ParallelAgent(
        name="intake_stage",
        description="Reads the CV and the job posting at the same time.",
        sub_agents=[build_cv_parser(), build_job_analyzer()],
    )

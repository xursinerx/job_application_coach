"""Gap analysis and letter loop on mock data, for testing before the full pipeline is wired."""

from google.adk.agents import SequentialAgent

from .agents.gap_analyst import build_gap_analyst
from .agents.mock_intake import build_mock_intake
from .agents.writing_stage import build_writing_stage


def build_dev_pipeline() -> SequentialAgent:
    return SequentialAgent(
        name="coach_pipeline_mock",
        description="Gap analysis and cover letter loop on mock CV and job data.",
        sub_agents=[build_mock_intake(), build_gap_analyst(), build_writing_stage()],
    )

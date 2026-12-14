"""DEVELOPMENT ONLY: `adk web` app that runs Person B's agents on mock_state.json.

Pick "job_coach_mock" in adk web and send any message. Remove at integration.
"""

from job_coach.dev_pipeline import build_dev_pipeline

root_agent = build_dev_pipeline()

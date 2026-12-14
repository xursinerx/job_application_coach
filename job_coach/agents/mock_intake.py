"""DEVELOPMENT ONLY: stands in for Person A's intake_stage until integration.

Loads cv_profile and job_requirements from mock_state.json into session state,
as JSON text, which is the form the real cv_parser / job_analyzer write.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from ..config import PROJECT_ROOT

MOCK_STATE_PATH = PROJECT_ROOT / "mock_state.json"


def load_mock_state(path: Path = MOCK_STATE_PATH) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v if isinstance(v, str) else json.dumps(v, indent=2, ensure_ascii=False) for k, v in data.items()}


class MockIntake(BaseAgent):
    """Writes the mock state, then hands over to the next stage."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = load_mock_state()
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[types.Part(text=f"[mock intake] Loaded {', '.join(state)} from mock_state.json.")],
            ),
            actions=EventActions(state_delta=state),
        )


def build_mock_intake() -> MockIntake:
    return MockIntake(name="mock_intake", description="Development stand-in for intake_stage.")

"""Runs the intake stage with a scripted fake model instead of a real LLM."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from typing import AsyncGenerator

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from job_coach.agents import cv_parser, job_analyzer
from job_coach.agents.intake_stage import build_intake_stage


def _text(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def _call(name: str, args: dict) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])
    )


def _tool_result(req: LlmRequest) -> dict | None:
    last = req.contents[-1] if req.contents else None
    if last and last.parts and last.parts[-1].function_response:
        return last.parts[-1].function_response.response
    return None


class ScriptedLlm(BaseLlm):

    model: str = "scripted"
    cv_path: str = ""
    posting_path: str = "posting_ml_engineer.txt"
    tool_results: dict = {}
    instructions_seen: dict = {}

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        system = str(llm_request.config.system_instruction or "")
        result = _tool_result(llm_request)

        if "You parse CVs" in system:
            self.instructions_seen["cv_parser"] = system
            if result is None:
                yield _call("read_cv", {"file_path": self.cv_path})
            elif result.get("status") == "error":
                self.tool_results["read_cv"] = result
                yield _text(json.dumps({"error": result["error_message"]}))
            else:
                self.tool_results["read_cv"] = result
                # messy on purpose: code fences, a sentence around it, no projects field
                yield _text('```json\nHere is the profile: {"name": "Jane Doe", "skills": ["Python"], '
                            '"languages": ["Finnish (native)"], "experience": [], "education": []}\n```')
        elif "You analyse job postings" in system:
            self.instructions_seen["job_analyzer"] = system
            if result is None:
                yield _call("read_job_posting_file", {"file_path": self.posting_path})
            else:
                self.tool_results["read_job_posting_file"] = result
                yield _text('{"title": "Machine Learning Engineer", "company": "Brightleaf Health", '
                            '"must_have": ["Python", "SQL"]}')
        else:
            raise AssertionError(f"Unexpected agent instruction: {system[:80]!r}")


def _run(fake: ScriptedLlm) -> dict:
    for module in (cv_parser, job_analyzer):
        module.MODEL = fake
    root = build_intake_stage()

    async def go():
        runner = InMemoryRunner(agent=root, app_name="test")
        session = await runner.session_service.create_session(app_name="test", user_id="u")
        msg = types.Content(role="user", parts=[types.Part(text=f"CV: {fake.cv_path}, job: {fake.posting_path}")])
        async for _ in runner.run_async(user_id="u", session_id=session.id, new_message=msg):
            pass
        final = await runner.session_service.get_session(app_name="test", user_id="u", session_id=session.id)
        return final.state

    return asyncio.run(go())


@pytest.fixture(autouse=True)
def restore_models():
    saved = {m: m.MODEL for m in (cv_parser, job_analyzer)}
    yield
    for m, model in saved.items():
        m.MODEL = model


@pytest.fixture
def cv_file(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("Jane Doe\nPython developer\nSuomi, äidinkieli", encoding="utf-8")
    return str(path)


def test_intake_fills_both_state_keys(cv_file):
    fake = ScriptedLlm(cv_path=cv_file, tool_results={}, instructions_seen={})
    state = _run(fake)

    assert fake.tool_results["read_cv"]["status"] == "success"
    assert "Python developer" in fake.tool_results["read_cv"]["text"]
    assert fake.tool_results["read_job_posting_file"]["status"] == "success"

    profile = json.loads(state["cv_profile"])
    assert profile["name"] == "Jane Doe"
    assert profile["languages"] == ["Finnish (native)"]
    assert profile["projects"] == []

    job = json.loads(state["job_requirements"])
    assert job["company"] == "Brightleaf Health"
    assert job["nice_to_have"] == [] and job["responsibilities"] == []


def test_cv_parser_is_told_todays_date(cv_file):
    fake = ScriptedLlm(cv_path=cv_file, tool_results={}, instructions_seen={})
    _run(fake)
    assert f"Today is {date.today().isoformat()}" in fake.instructions_seen["cv_parser"]
    assert "TODAY" not in fake.instructions_seen["cv_parser"]


def test_missing_cv_ends_as_error_json():
    fake = ScriptedLlm(cv_path="no_such_cv.pdf", tool_results={}, instructions_seen={})
    state = _run(fake)

    assert fake.tool_results["read_cv"]["status"] == "error"
    profile = json.loads(state["cv_profile"])
    assert "not found" in profile["error"]
    assert json.loads(state["job_requirements"])["title"] == "Machine Learning Engineer"

"""Runs the intake stage with a scripted fake model instead of a real LLM."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from typing import AsyncGenerator

import pytest
from google.adk.agents import SequentialAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from job_coach.agents import cv_parser, gap_analyst, job_analyzer, letter_critic, letter_writer
from job_coach.agents.coaching_stage import build_coaching_stage
from job_coach.agents.gap_analyst import build_gap_analyst
from job_coach.agents.intake_stage import build_intake_stage
from job_coach.agents.writing_stage import build_writing_stage

FAKE_MODEL_MODULES = (cv_parser, job_analyzer, gap_analyst, letter_writer, letter_critic)

PROFILE = (
    '```json\nHere is the profile: {"name": "Jane Doe", "skills": ["Python"], '
    '"languages": ["Finnish (native)"], "experience": [], "education": []}\n```'
)
JOB = '{"title": "Machine Learning Engineer", "company": "Brightleaf Health", "must_have": ["Python", "Finnish"]}'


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
    cv_replies: list = []
    tool_results: dict = {}
    instructions_seen: dict = {}
    gap_analyst_calls: int = 0
    letter_writer_calls: int = 0

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        system = str(llm_request.config.system_instruction or "")
        result = _tool_result(llm_request)

        if "You parse CVs" in system:
            self.instructions_seen["cv_parser"] = system
            if result is None:
                yield _call("read_cv", {"file_path": self.cv_path})
                return
            self.tool_results["read_cv"] = result
            if result.get("status") == "error":
                yield _text(json.dumps({"error": result["error_message"], "skills": []}))
            else:
                yield _text(self.cv_replies.pop(0) if self.cv_replies else PROFILE)
        elif "You analyse job postings" in system:
            if result is None:
                yield _call("read_job_posting_file", {"file_path": self.posting_path})
            else:
                self.tool_results["read_job_posting_file"] = result
                yield _text(JOB)
        elif "gap analyst" in system:
            self.gap_analyst_calls += 1
            yield _text('{"fit_score": 50}')
        elif "write tailored cover letters" in system:
            self.letter_writer_calls += 1
            yield _text("Dear hiring team, ...")
        elif "reviewing a cover letter" in system:
            yield _text("APPROVED") if result is not None else _call("approve_letter", {})
        else:
            raise AssertionError(f"Unexpected agent instruction: {system[:80]!r}")


def _pipeline():
    return SequentialAgent(
        name="pipeline",
        sub_agents=[build_intake_stage(), build_coaching_stage([build_gap_analyst(), build_writing_stage()])],
    )


def _run(fake: ScriptedLlm, build=build_intake_stage, runs: int = 1) -> dict:
    for module in FAKE_MODEL_MODULES:
        module.MODEL = fake
    root = build()

    async def go():
        runner = InMemoryRunner(agent=root, app_name="test")
        session = await runner.session_service.create_session(app_name="test", user_id="u")
        texts = []
        for _ in range(runs):
            msg = types.Content(role="user", parts=[types.Part(text=f"CV: {fake.cv_path}, job: {fake.posting_path}")])
            async for event in runner.run_async(user_id="u", session_id=session.id, new_message=msg):
                for part in event.content.parts if event.content and event.content.parts else []:
                    if part.text:
                        texts.append(part.text)
        final = await runner.session_service.get_session(app_name="test", user_id="u", session_id=session.id)
        return {"state": final.state, "texts": texts}

    return asyncio.run(go())


@pytest.fixture(autouse=True)
def restore_models():
    saved = {m: m.MODEL for m in FAKE_MODEL_MODULES}
    yield
    for m, model in saved.items():
        m.MODEL = model


@pytest.fixture
def cv_file(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("Jane Doe\nPython developer\nSuomi, äidinkieli", encoding="utf-8")
    return str(path)


def make_fake(cv_path, cv_replies=None) -> ScriptedLlm:
    return ScriptedLlm(cv_path=cv_path, cv_replies=list(cv_replies or []), tool_results={}, instructions_seen={})


def test_intake_fills_both_state_keys(cv_file):
    fake = make_fake(cv_file)
    state = _run(fake)["state"]

    assert fake.tool_results["read_cv"]["status"] == "success"
    assert "Python developer" in fake.tool_results["read_cv"]["text"]
    assert fake.tool_results["read_job_posting_file"]["status"] == "success"

    profile = json.loads(state["cv_profile"])
    assert profile["name"] == "Jane Doe"
    assert profile["projects"] == []

    job = json.loads(state["job_requirements"])
    assert job["company"] == "Brightleaf Health"
    assert job["nice_to_have"] == [] and job["responsibilities"] == []


def test_languages_are_counted_as_skills(cv_file):
    profile = json.loads(_run(make_fake(cv_file))["state"]["cv_profile"])
    assert profile["languages"] == ["Finnish (native)"]
    assert profile["skills"] == ["Python", "Finnish (native)"]


def test_cv_parser_is_told_todays_date(cv_file):
    fake = make_fake(cv_file)
    _run(fake)
    assert f"Today is {date.today().isoformat()}" in fake.instructions_seen["cv_parser"]
    assert "TODAY" not in fake.instructions_seen["cv_parser"]


def test_good_intake_runs_the_whole_pipeline(cv_file):
    fake = make_fake(cv_file)
    _run(fake, build=_pipeline)
    assert fake.gap_analyst_calls == 1
    assert fake.letter_writer_calls == 1


def test_missing_cv_stops_gap_analysis_and_letter():
    fake = make_fake("no_such_cv.pdf")
    result = _run(fake, build=_pipeline)

    assert fake.tool_results["read_cv"]["status"] == "error"
    assert json.loads(result["state"]["cv_profile"]) == {"error": "CV file not found: no_such_cv.pdf"}
    assert fake.gap_analyst_calls == 0
    assert fake.letter_writer_calls == 0
    assert sum("Could not read the CV: CV file not found" in t for t in result["texts"]) == 1


def test_empty_reply_on_second_run_does_not_reuse_old_profile(cv_file):
    fake = make_fake(cv_file, cv_replies=[PROFILE, ""])
    result = _run(fake, build=_pipeline, runs=2)

    assert result["state"]["cv_profile"] == ""
    assert fake.gap_analyst_calls == 1
    assert fake.letter_writer_calls == 1
    assert any("Could not read the CV: the model gave no usable result" in t for t in result["texts"])

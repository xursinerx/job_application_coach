# Design rationale

Why the Job Application Coach is built the way it is. This is source material
for the "design choices" part of the final report and for the agents table.

## 1. Why several agents instead of one

One agent with every tool and a long prompt could in principle produce the
same pack. We split the work because the sub-tasks need different things:

- **Different inputs.** Parsing a CV and analysing a posting are unrelated
  reading tasks. Writing a letter needs both results plus the gap analysis.
- **Different attitudes.** The writer should be persuasive and the critic
  should be sceptical. One prompt asking for both tends to approve its own
  work.
- **Smaller prompts.** Each agent sees only the state keys it needs
  (`include_contents="none"` for the reasoning agents), so prompts stay short,
  cheaper and easier to debug. That matters on a shared university model
  server.
- **Parallel development.** The state contract let two people build halves
  separately and test them on mock data.

## 2. Orchestration patterns

| Pattern | Where | Why this pattern here |
|---|---|---|
| **Sequential** | `coach_pipeline` (root) | The stages depend on each other: the gap needs both parsed inputs, the letter needs the gap, the report needs everything. A fixed order is the simplest correct design, and it makes the trace easy to read. |
| **Parallel** | `intake_stage` (`cv_parser` with `job_analyzer`) | Neither input depends on the other, so running them at the same time cuts wall-clock time. They write different state keys (`cv_profile`, `job_requirements`), so they cannot overwrite each other. |
| **Parallel** | `writing_stage` (`letter_loop` with `interview_prep`) | Interview questions need the profile, posting and gap report but not the letter, so they are written while the letter is being revised. |
| **Loop** (generator-critic) | `letter_loop` (`letter_writer` → `letter_critic`, max 3) | A cover letter improves noticeably with one or two rounds of targeted feedback. The critic decides when the letter is good enough by calling `approve_letter`, which ends the loop. `max_iterations=3` caps cost and guarantees the run ends. |

**Alternatives we considered:**

- **An LLM coordinator that routes to sub-agents** (ADK `transfer_to_agent`).
  This is more flexible, but the order of our stages never changes, so a
  router would only add another place to fail and make runs less repeatable.
  We kept the autonomy where it adds value: which tool arguments to use, how
  far to adjust the score, and when the letter is finished.
- **A single self-revising writer.** This is cheaper, but a model grading its
  own draft is lenient. A separate critic gives stricter, more useful
  feedback. Even so, our first real run showed the critic approving the first
  draft with 5/5 everywhere despite stock phrases. Asking it to *first* check
  and quote a list of concrete problems (stock phrases, overclaims, invented
  facts, missing skills claimed, too little evidence, length), and capping any
  criterion with a problem at 3/5, made it catch real issues. The writer then
  revised exactly those, and the critic approved the second draft.
- **ADK 2.x `Workflow`.** ADK 2.16 marks `SequentialAgent`, `ParallelAgent`
  and `LoopAgent` as deprecated in favour of `Workflow`. We kept the classic
  workflow agents: they map one-to-one onto the patterns from Lecture 4, they
  still work fully in 2.16.1, and the version is pinned in `requirements.txt`.

## 3. How agents communicate: session state only

Agents never call each other. Each `LlmAgent` writes one key with
`output_key`, and later agents read keys with `{key}` placeholders. The
contract (`cv_profile`, `job_requirements`, `gap_report`, `cover_letter`,
`critic_feedback`, `letter_approved`, `interview_questions`, `report_path`)
was fixed on Day 1.

- It makes each agent testable on its own: `mock_state.json` plus a mock
  intake step let the reasoning half run before the intake half existed.
- Parallel branches share one state, so each branch writes its own keys.
- `{critic_feedback?}` and `{cover_letter?}` are optional placeholders, empty
  on the first pass, so one writer prompt serves both drafting and revising.

We ask for JSON in the prompt instead of using a Pydantic `output_schema`,
because an agent with `output_schema` cannot also call tools, and
`gap_analyst` must call `compute_skill_overlap`.

## 4. Deterministic code where the LLM is weak

Each of these is a small piece of code doing a job that LLMs do unreliably:

| Code | Job | Why not the LLM |
|---|---|---|
| `compute_skill_overlap` (tool) | Matches skills with aliases (`k8s` = `kubernetes`), word-based rules (`Java` ≠ `JavaScript`) and implied skills (PyTorch → machine learning, which counts only on an exact match), and computes a base score: 75 % must-have coverage + 25 % nice-to-have coverage | A pure LLM score varies from run to run and cannot be explained. The LLM may adjust the base by at most ±10 points, with a written reason, for things word matching cannot see (seniority, related experience). |
| `approve_letter` (tool) | Sets `escalate=True` to end the loop, and sets `letter_approved` | Ending the loop is a decision the critic makes, but it is carried out through a tool call, so it shows clearly in the trace. |
| `count_letter_words` (callback) | Gives the critic the exact word count | LLMs count words badly, and length is one of the four criteria. |
| `finalise_critic_feedback` (callback) | Sets `critic_feedback` to exactly `APPROVED` after an approval | The model sometimes writes its scores in the same turn as the tool call, and ADK joins them into one string. |
| `clean_gap_report`, `clean_cover_letter` (callbacks) | Strip code fences and chatter, clamp `fit_score` to 0-100, fill missing fields | Models often ignore "JSON only, no code fences". Repairing it in code is cheaper and more reliable than asking again. |
| `_reset_letter_state` (callback) | Clears the old letter when the loop starts | `adk web` reuses a session between runs, and a stale `letter_approved=True` would be wrong. |

## 5. Why the system is fully agentic

No output is hard-coded. The agents decide which skills to pass to the
matching tool, how much to adjust the score and why, what the letter says,
which revisions it needs, and when it is good enough. Code only measures
(overlap, word count), repairs formatting, and enforces limits (at most 3
rounds).

## 6. Model and infrastructure

- **Lehmus AI** (University of Oulu) through ADK's LiteLLM adapter (`openai/<id>`
  against the Lehmus `/v1` base URL). It is provided for the course, so the
  team needs no paid API key, and CV data stays on university infrastructure.
  The downside is that it only works on the university network or VPN.
- One model for all agents, set by `JOB_COACH_MODEL` in `job_coach/.env`.
  Currently: Gemma 4 31B (`jwwqblcgkizlhxjjbkcp`).
- Cost and quota control: at most 3 loop rounds, `include_contents="none"` on
  the reasoning agents, and character caps on the CV and posting text.

## 7. Tuning on the real model (Lehmus, Gemma 4 31B)

Three runs of the Person B half on `mock_state.json`, each 73-91 s:

| Run | Problem seen | Fix |
|---|---|---|
| 1 | Skills sent with literal quotes (`"\"Python\""`) | The tool strips quotes before matching |
| 1 | "Machine learning" listed as missing although the CV has PyTorch and scikit-learn | Implied skills in the tool; the prompt tells `gap_analyst` to keep the lists consistent with its own adjustment |
| 1 | Critic approved the first draft with 5/5 everywhere | The problem checklist and the 3/5 cap described in section 2 |
| 1 | `critic_feedback` = scores + `APPROVED` joined together | `finalise_critic_feedback` callback |
| 2 | Letter said the candidate is "working through certification materials", copied from a gap *recommendation* | The writer is told recommendations are future suggestions; the critic checks for exactly this |
| 3 | None: two rounds, honest gap paragraph, approved at 262 words | |

## 8. Known limitations

- Skill matching is lexical plus aliases. Synonyms outside the alias list
  ("statistical modelling" vs "machine learning") are left to the LLM's ±10
  adjustment.
- The critic shares the writer's model, so it can share the same blind spots.
- If the loop ends without approval, the pack contains the last draft and
  says it was not approved (`letter_approved = False`).

## 9. Agents table (for `AI Engineering - Agents.pptx`)

| Agent | Type | Role | Reads (state) | Writes (state) | Tools | Owner |
|---|---|---|---|---|---|---|
| `coach_pipeline` | SequentialAgent | Root; runs the four stages in order | none | none | none | A + B |
| `intake_stage` | ParallelAgent | Runs CV and posting analysis at the same time | none | none | none | A |
| `cv_parser` | LlmAgent | CV → structured profile | user message (file path) | `cv_profile` | `read_cv` | A |
| `job_analyzer` | LlmAgent | Posting → requirements | user message (URL/text) | `job_requirements` | `fetch_job_posting` | A |
| `gap_analyst` | LlmAgent | Fit score, matches, gaps, how to close each gap | `cv_profile`, `job_requirements` | `gap_report` | `compute_skill_overlap` | B |
| `writing_stage` | ParallelAgent | Letter loop alongside interview prep | none | none | none | B |
| `letter_loop` | LoopAgent (max 3) | Revise until approved | none | resets letter keys | none | B |
| `letter_writer` | LlmAgent | Draft / revise the cover letter | `cv_profile`, `job_requirements`, `gap_report`, `cover_letter?`, `critic_feedback?` | `cover_letter` | none | B |
| `letter_critic` | LlmAgent | Score the draft against a rubric; approve or give notes | `cover_letter`, `letter_word_count`, `cv_profile`, `job_requirements`, `gap_report` | `critic_feedback`, `letter_approved` | `approve_letter` | B |
| `interview_prep` | LlmAgent | 10 likely questions with answer angles | `cv_profile`, `job_requirements`, `gap_report` | `interview_questions` | none | A |
| `report_writer` | LlmAgent | Merge everything into one Markdown pack and save it | all of the above | `report_path` | `save_report` | A |

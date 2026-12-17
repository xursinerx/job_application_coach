# Job Application Coach

A multi-agent system built with [Google ADK](https://google.github.io/adk-docs/). Give it a CV and a job posting, and it writes an application pack to `output/` as one Markdown file:

1. **Match report**: a fit score from 0 to 100, matched and missing skills, strengths, and how to close each gap
2. **Cover letter**, rewritten until a critic agent approves it (at most 3 rounds)
3. **10 likely interview questions**, each with why it is asked and an answer angle drawn from the CV

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/xursinerx/job_application_coach.git
cd job_application_coach
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Copy `job_coach/.env.example` to `job_coach/.env` and fill in your Lehmus AI API key and model id. The agents use the University of Oulu's Lehmus AI server through ADK's LiteLLM adapter, so you must be on the University network or VPN.

## Run

From the repo root:

```bash
adk web             # browser UI at http://localhost:8000, pick "job_coach"
adk run job_coach   # terminal chat
```

Example message: `Analyse my CV cv_aino_virtanen.pdf against posting_ml_engineer.txt`

The CV can be PDF, DOCX, TXT or Markdown. File names are looked up in `samples/`; any other path also works. The posting can be a file, a URL or text pasted into the message. A full run takes a few minutes and ends with the path of the saved report.

Samples (all fictional):

| CV | Posting |
|---|---|
| `cv_aino_virtanen.pdf` (ML engineer) | `posting_ml_engineer.txt` |
| `cv_mikko_korhonen.docx` (data analyst) | `posting_data_analyst.txt` |

Real CVs go in `samples/private/`, which git ignores.

### Notes on `adk web`

- **Type file names, don't attach files.** The tools read the CV and posting from disk, so give a file name or path in the message. The paperclip button sends the file itself to the model, and Lehmus rejects an attached PDF with `NotFoundError: Error code: 404`. The attachment stays in the session's history and is sent again with every later message, so after this error click **New session** before trying again.
- **The chat shows every agent's working steps.** `adk web` is ADK's developer UI: each agent's output appears as its own message, including the JSON from `cv_parser`, `job_analyzer` and `gap_analyst`, each letter draft and the critic's notes. This is useful for following the pipeline, but it is not meant as the end-user view. The readable result is the saved report in `output/`, whose path is the last message.

## Architecture

The root agent is a `SequentialAgent` and the pipeline uses all three ADK workflow patterns: sequential, parallel and loop.

```mermaid
flowchart TD
    U([CV + job posting]) --> P

    subgraph P["coach_pipeline (Sequential)"]
        direction TB
        subgraph I["intake_stage (Parallel)"]
            CV["cv_parser<br/><i>read_cv</i>"]
            JA["job_analyzer<br/><i>read_job_posting_file, fetch_job_posting</i>"]
        end
        subgraph C["coaching_stage (Sequential), skipped if intake failed"]
            direction TB
            GA["gap_analyst<br/><i>compute_skill_overlap</i>"]
            subgraph W["writing_stage (Parallel)"]
                subgraph L["letter_loop (Loop, max 3)"]
                    direction TB
                    LW[letter_writer] --> LC["letter_critic<br/><i>approve_letter</i>"]
                end
                IP[interview_prep]
            end
            RW["report_writer<br/><i>save_report</i>"]
            GA --> W --> RW
        end
        I --> C
    end

    RW --> R([output/*.md])
```

1. **Intake (parallel).** `cv_parser` reads the CV and turns it into a JSON profile; at the same time `job_analyzer` reads the posting and lists its must-have and nice-to-have skills.
2. **Coaching (sequential).** If either input could not be read, the user gets one clear message and nothing else runs. Otherwise:
   - `gap_analyst` calls `compute_skill_overlap`, a plain Python skill match that gives the fit score a fixed base. The model may move it by at most 10 points and must say why.
   - `writing_stage` runs two things at once: the cover letter loop, and `interview_prep`, which writes the questions from the gap report.
   - In the loop, `letter_writer` drafts the letter and `letter_critic` reviews it. The critic ends the loop by calling `approve_letter`, which sets ADK's `escalate` flag; otherwise it sends notes back for another draft. Before the critic runs, code counts the words, finds stock phrases and lists numbers that are not in the CV profile, and gives all three to the critic, because the model is unreliable at each.
   - `report_writer` writes the summary and match report and saves everything with `save_report`. The letter and questions are taken straight from state, so the model cannot shorten or reword them. If the letter was never approved, the report says so and includes the critic's last notes.

Agents pass data only through session state: each `LlmAgent` writes one key with `output_key`, and later agents read it with `{key}` placeholders.

| State key | Written by | Read by |
|---|---|---|
| `cv_profile` | `cv_parser` | `gap_analyst`, `letter_writer`, `letter_critic`, `interview_prep`, `report_writer` |
| `job_requirements` | `job_analyzer` | `gap_analyst`, `letter_writer`, `letter_critic`, `interview_prep`, `report_writer` |
| `gap_report` | `gap_analyst` | `letter_writer`, `letter_critic`, `interview_prep`, `report_writer` |
| `cover_letter` | `letter_writer` | `letter_critic`, `save_report` |
| `critic_feedback` | `letter_critic` | `letter_writer`, `save_report` |
| `letter_approved` | `approve_letter` | `save_report` (marks a letter that was never approved) |
| `interview_questions` | `interview_prep` | `save_report` |
| `report_path` | `save_report` | the user |

Code also writes a few helper keys: `skill_overlap` (the tool's result, used to check the score the model reports) and `letter_word_count`, `letter_stock_phrases` and `letter_unsupported_numbers` (worked out before each critic turn and shown to the critic).

Callbacks clean each agent's output (they strip code fences and check the JSON) and clear the previous run's state, because `adk web` reuses the session.

### Tools

| Tool | Used by | What it does |
|---|---|---|
| `read_cv` | `cv_parser` | Reads PDF (PyMuPDF, column-aware), DOCX (python-docx, including tables) or TXT |
| `read_job_posting_file` | `job_analyzer` | Reads a posting saved as a file |
| `fetch_job_posting` | `job_analyzer` | Downloads a posting URL and extracts its text (requests + BeautifulSoup) |
| `compute_skill_overlap` | `gap_analyst` | Matches CV skills to job skills (aliases, alternatives, degrees) and returns a base fit score |
| `approve_letter` | `letter_critic` | Approves the letter and ends the loop |
| `save_report` | `report_writer` | Assembles the report and saves it to `output/` |

## Design rationale

**Why these patterns.** Each stage uses the pattern that fits how its steps depend on each other.

- **Sequential at the top.** The gap analysis needs both parsed inputs, the letter needs the gap analysis and the report needs everything, so a fixed order is the simplest correct design and every run is easy to trace. We considered an LLM coordinator that hands work to sub-agents, but the order never changes, so a router would only add a step that can go wrong and make runs less repeatable.
- **Parallel where steps are independent.** Reading the CV and the posting do not depend on each other, and the interview questions need the gap report but not the letter. Running these side by side saves time on the shared Lehmus server, where a full run takes a few minutes. The two branches of each parallel stage write different state keys, so they cannot overwrite each other.
- **Writer-critic loop for the letter.** A separate critic is stricter than a writer grading its own draft, and one or two rounds of specific notes improve the letter noticeably. The loop stops after 3 rounds so every run ends; an unapproved letter is still saved, marked as such, with the critic's last notes.

**Why agents share only state.** Agents never call each other. Each writes one state key and later agents read it, so every agent can be tested on its own (the mock pipeline runs the gap analysis and letter loop on `mock_state.json`), and the state keys are the whole contract between the two halves of the system. We ask for JSON in the prompt and repair it in callbacks instead of using `output_schema`. We decided this on Day 1, expecting `output_schema` to rule out tools as in earlier ADK versions; ADK 2.16 supports both together, but by then the prompt-and-callback approach was working and we had not tested structured output through LiteLLM and Lehmus.

**Code where the model is unreliable.** The agents decide what to pass to the tools, how far to adjust the score, what the letter says and when it is good enough. Code only measures, repairs and enforces limits, in the places where testing on the real model showed the LLM alone was unreliable:

- The fit score starts from `compute_skill_overlap`, which reads the job's requirement lists and the CV's education from state, so the model cannot reword them. The model may move the score by at most 10 points with a reason, and a callback enforces that limit. Before this, the same CV and posting could get different scores, and the model once moved a score by 28 points.
- Word count and stock phrases ("I am eager", "perfect match") are found by code and shown to the critic, because the model got both wrong. Before this, the critic rejected all three drafts in our first full runs; afterwards letters were approved in the first or second round.
- Numbers in the draft that are not in the CV profile are listed for the critic, which treats each one as a problem unless the profile says the same thing in other words. Numbers are compared by value, so "1,200", "1 200" and "1200" match, as do "2M" and "2 million"; dates such as a date line are skipped, and a number that is only in the job posting is marked as such, because it is fine in a sentence about the job.
- Checking letters by hand found an invented graduation year, a stronger verb than the CV used and a raised language level, so the writer and critic prompts also keep every fact exactly as strong as the CV states it.
- Ending the loop goes through the `approve_letter` tool, so the critic's decision is visible in the trace.
- Callbacks strip code fences and chatter from the model's JSON and fill in missing fields, which is cheaper and more reliable than asking the model again.

**Why the classic workflow agents.** ADK 2.16 marks `SequentialAgent`, `ParallelAgent` and `LoopAgent` as deprecated in favour of `Workflow`. We kept them because they map directly onto the sequential, parallel and loop patterns and still work fully in the pinned version.

**Known limitations.** Skill matching is word-based with aliases, so synonyms outside the alias list are left to the model's 10-point adjustment. The critic uses the same model as the writer, so it can miss the same small factual slips; checking letters by hand is still worth doing. There is no end-user interface: `adk web` and `adk run` show the agents' intermediate output, and attaching a PDF in `adk web` fails (see the notes under Run).

## Test

```bash
pytest
```

The tests need no model or network: tool tests call the tools directly, and pipeline tests run the real agents with a scripted fake model.

## Layout

```
job_coach/
  agent.py        # defines root_agent (loaded by adk)
  config.py       # model and settings
  agents/         # one file per agent and workflow stage
  tools/          # function tools the agents call
  dev_pipeline.py # gap analysis and letter loop on mock data
job_coach_mock/   # exposes dev_pipeline to adk web for testing without intake
samples/          # fictional sample CVs and postings
tests/
output/           # generated reports (git-ignored)
mock_state.json   # mock intake data used by job_coach_mock
```

## Who built what

| | Ursa | Leevi |
|---|---|---|
| Agents | `cv_parser`, `job_analyzer`, `interview_prep`, `report_writer` | `gap_analyst`, `letter_writer`, `letter_critic` |
| Workflow agents | `intake_stage` (Parallel), `coaching_stage` (Sequential) | `letter_loop` (Loop), `writing_stage` (Parallel) |
| Tools | `read_cv`, `read_job_posting_file`, `fetch_job_posting`, `save_report` | `compute_skill_overlap`, `approve_letter` |
| Pipeline | Wiring `coach_pipeline` | |
| Output checks | Cleanup for the CV profile, job requirements and interview questions; report assembly | Cleanup for the gap report and letter loop; the score limit; word count, stock-phrase and number checks; keeping letter facts as strong as the CV; degree matching |
| Test data | Sample CVs and postings | `mock_state.json`, mock pipeline |
| Docs | README, architecture diagram | Design rationale |

Together: end-to-end runs, tuning on the real model and reviewing each other's pull requests.

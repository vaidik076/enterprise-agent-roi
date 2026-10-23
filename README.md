# Enterprise Agent ROI Evaluation System

Enterprise AI platform for generating, evaluating, and prioritizing synthetic AI agents using ROI analytics, scoring, and an interactive dashboard.

## Current status (as of now)

This repository is at a working MVP checkpoint for the enterprise-agent ROI platform. The core project structure is in place, including:

- synthetic agent generation and scoring flow
- ROI calculation and ranking logic
- evaluation engine with trace-based scoring
- RCA, ownership mapping, and recommendation generation
- JSON output generation for demo runs
- dashboard support for reviewing campaign results

This is a good stopping point to continue from on the next machine/project setup. The next phase should focus on hardening the system, improving persistence, UI/UX polish, and mapping the demo into a production-ready workflow.

Recommended next steps for continuation:

- connect the pipeline to real enterprise data sources
- add persistent storage and export/import workflows
- improve dashboard filtering and analytics views
- add tests for scoring, ROI, and recommendation modules
- package the app for deployment and operational use

## What is included

- Synthetic enterprise agent generation
- ROI calculation and ranking
- Evaluation and readiness scoring
- Demo pipeline output written to JSON
- Streamlit dashboard for reviewing demo results

## Requirements

- Python 3.10 or newer
- `pip`
- Optional: Docker for the containerized demo

## Install

From the repository root, create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks script execution, run this first in the same session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

## Run the main pipeline

This script generates agents, calculates ROI, ranks them, and writes CSV outputs into `output/`:

```powershell
python main.py
```

## Run the demo pipeline

This creates sample trace data and writes JSON outputs into `output/demo/`:

```powershell
python run_demo.py
```

## Run the dashboard

The dashboard reads JSON files from `output/demo/` by default. Run the demo first so the dashboard has data to display:

```powershell
streamlit run dashboard/app.py
```

Then open the local URL shown in the terminal, usually `http://localhost:8501`.

## Run with Docker

Use Docker if you want a single command that runs the demo and dashboard together:

```powershell
docker build -t enterprise-agent-roi:demo .
docker run --rm -p 8501:8501 -v "%cd%:/app/output" enterprise-agent-roi:demo
```

Open `http://localhost:8501` in your browser after the container starts.

## Output files

- `output/roi_results.csv` from the ROI pipeline
- `output/evaluation_results.csv` from the evaluation engine
- `output/demo/*.json` from the demo pipeline

## Troubleshooting

- If imports fail, make sure you are running commands from the repository root and that the virtual environment is active.
- If `streamlit` is not found, install dependencies again with `pip install -r requirements.txt`.
- If package installation is blocked in your environment, use the Docker option above.

## Hybrid ROI run (simulated + real data)

`python run_hybrid.py` simulates 100 enterprise agents with realistic, seeded traces and writes
unit economics (success rate, cost per accepted task, ROI %, payback) to `output/hybrid/`.

```
python run_hybrid.py                        # reproducible (seed 42)
python run_hybrid.py --seed 7 --traces 20   # different run
python run_hybrid.py --aidev-pr data/aidev/pull_request.parquet --aidev-commits data/aidev/pr_commits.parquet
streamlit run dashboard/app.py              # reads output/hybrid (set the folder in the sidebar)
```

**What is real and what is assumed**
- Simulated: agent catalogue and trace behaviour. Success-rate ranges are loosely anchored to public SWE-bench-style resolution rates.
- Real (optional): merge outcome, latency and commit counts from the public AIDev dataset (arXiv 2602.09185). Download the small `pull_request.parquet` and `pr_commits.parquet` from https://huggingface.co/datasets/hao-li/AIDev (avoid the 1.5 GB `all_pull_request.parquet`).
- Assumed: token usage for AIDev PRs, token price, developer hourly cost, hours saved, review and rework time.
- **Every assumption lives in `config/assumptions.py`.** Edit it to match your own numbers. Do not present the simulated results as measured company ROI.

Run the tests with `python -m pytest`.

## Evidence and confidence

Every insight carries a **confidence level** that depends on which evidence is connected (source control, CI/CD,
testing, LLM platform, project management, business KPIs, code quality, security, cloud, AI agents). The
evidence sources, their weights and which insight needs which source live in `evidence/catalog.py`.

`confidence = coverage x sample_factor`
- `coverage`: weight of the required sources that are present, divided by the weight of all required sources
- `sample_factor = n / (n + 10)`: few observations means low trust
- one system alone is capped at 94%, because the top band ("strong evidence") needs multiple systems

The weights and the formula are design choices, not an industry standard. Change them in `evidence/catalog.py`
and `evidence/confidence.py`. For the real AIDev data only source control is available, so the accepted rate
gets about 94% and business ROI about 44%. The simulated agents are spread over six situations from the project
brief (no AI agents, coding agent only, no test results, and so on).

## LLM as judge

`python run_judge.py` reviews pull requests (title and description) and simulated agent runs against a fixed
1-to-5 rubric, then compares its verdicts with what human maintainers really decided.

```
python run_judge.py                                                  # simulated runs, rule-based reviewer
python run_judge.py --aidev-pr data/aidev/pull_request.parquet --sample 10
```

| Backend | Settings to put in your `.env` file |
|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` (optional `JUDGE_MODEL`) |
| `openai_compatible` | `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY`. Works with OpenAI, Groq, OpenRouter, and free local models through Ollama (`http://localhost:11434/v1`) |
| `rule_based` | Nothing to set. Simple heuristics, **not an LLM**; the dashboard says so |

Safeguards: the judge is never shown the human decision; the overall score and verdict are computed in code, not by
the LLM; content under review is fenced as untrusted (prompt-injection defence); invalid replies are retried once and
then replaced by the rule-based reviewer and labelled `rule_based_fallback`; a bad API key or model name stops the run;
the judge's confidence is capped because it only sees the description, not the code or tests.

Honesty checks: if the first 5 reviews all fail, the run stops and prints the reason (use `--allow-fallback` to continue
anyway). Agreement with human decisions is computed ONLY on reviews that really came from the LLM; reviews that fell
back to the rule-based reviewer are excluded and counted. On free tiers add `--delay 2` to avoid rate limits.

Limits: with title and description only, the judge can say how well a change is *explained*, not whether the code is
*correct*. Agreement with merge decisions is expected to be modest. Accuracy is always shown next to a naive baseline
(always guessing the most common outcome) and an AUC score (0.5 = chance).

## Secrets (`.env`)

API keys go in a file called `.env` in the project folder, never in the code.

```
python run_judge.py --init-env      # creates .env from the template .env.example (never overwrites yours)
```
Open `.env` in Notepad, fill in one option, save, and run `run_judge.py` as usual. If you do not know which
model name to use, fill in `JUDGE_BASE_URL` and `JUDGE_API_KEY` first and run `python run_judge.py --list-models`. It prints which settings it loaded
(names only, never the values). A key set in the terminal wins over the file. `.env` is listed in `.gitignore`, so
git will not upload it. Never share it or paste it in a chat. If a key is ever exposed, delete it in the provider's
console and create a new one.

## Dashboard

`streamlit run dashboard/app.py` has six tabs:
1. **Real data (AIDev):** accepted rate per AI tool with a 95% range and confidence, plus assumed cost per accepted task.
2. **Simulated agents (ROI):** ROI ranking of the 100 simulated agents, filterable by department, maturity and confidence.
3. **Which team should act:** problem runs per team, and the worst-ROI agents with the team that should fix them.
4. **Evidence & confidence:** what evidence is connected, what is missing, and what to connect next.
5. **LLM judge:** judge reviews, agreement with human decisions, and a drill-down per review.
6. **Task explorer:** the original per-run drill-down.

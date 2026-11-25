# Multilingual Helpdesk Model Router Based on Cost, Latency and Privacy

Modern enterprise helpdesks process multilingual support queries that vary widely in linguistic complexity, latency sensitivity, and data privacy requirements. Sending every request to a single large language model increases API cost, raises response latency, and risks unnecessary exposure of sensitive user information. This project is designed to implement a multilingual helpdesk model router supporting multiple languages that evaluates each incoming query and routes it across small and large models via the OpenRouter API according to configurable cost, latency, and privacy policies.

## Key Features

- Multilingual query language detection for incoming helpdesk inputs.
- Automated detection of personally identifiable information (PII) using regex patterns for Indian phone numbers, Indian ID formats, e-mail addresses, and account numbers.
- Policy-driven model selection balancing simulated inference cost, expected latency, and privacy policy flags.
- Automatic fallback routing when a primary model call fails or is unavailable, while keeping sensitive queries restricted to the privacy-designated model.
- Plain-language routing explanations and persistent SQLite logging with redacted query storage.
- Interactive Streamlit dashboard for inspecting routing behavior, simulated cost comparisons, and request logs.

## How It Works

1. **Language Detection:** Identify the language of the incoming helpdesk query using `langdetect`.
2. **Sensitive-Data Detection:** Scan the query with regex rules for PII (Indian phone/ID formats, e-mail addresses, account numbers, Luhn-checked payment cards).
3. **Complexity Estimate:** Estimate query complexity to determine whether a small or large model is appropriate.
4. **Policy Engine:** Combine privacy, complexity, simulated cost, and latency constraints to select the target model tier.
5. **Model Call with Fallback:** Invoke the selected model adapter and fall back to an eligible alternate model if the call fails.
6. **Plain-Language Explanation:** Generate a concise, human-readable explanation for why the chosen model was selected.
7. **Logged Decision:** Record the redacted query, routing decision, metadata, latency, and simulated cost metrics in SQLite.

## Tech Stack

- **Language:** Python 3.10+
- **API and Server:** FastAPI, Uvicorn
- **LLM Gateway:** OpenRouter API (small and large models)
- **Language Detection:** `langdetect`
- **PII Detection:** Regex-based rules (Indian phone/ID formats, e-mail, account numbers, payment cards)
- **Storage and Logging:** SQLite
- **Dashboard:** Streamlit
- **Evaluation:** Offline/live evaluation harness and Google Colab

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install pinned dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY=` if running in `live` mode.

## Configuration

- **`mode` (`mock` vs `live`):** `config.yaml` defaults to `mock`, which uses an offline mock adapter for deterministic development and testing. Setting `mode: live` (or `MMR_MODE=live`) routes requests to OpenRouter using `OPENROUTER_API_KEY`.
- **`models`:** Candidate small and large OpenRouter model IDs, initial latency estimates, and illustrative reference prices per million tokens.
- **`routing`, `privacy`, and `fallback`:** Policy thresholds (`max_cost_per_query_usd`, `max_latency_ms`, `complexity_threshold`, `keep_sensitive_on_private_tier`, `timeout_seconds`, `same_model_retries`). Runtime threshold overrides saved via the API are stored in SQLite without modifying `config.yaml`.
- **Simulated cost:** Free-tier OpenRouter models are billed at $0, so all cost figures shown by the router and dashboard are simulated from token counts multiplied by the reference prices in `config.yaml`.

## Running

- **API server:**
  ```powershell
  uvicorn mmr.main:app --app-dir src
  ```
- **Streamlit dashboard (with API running):**
  ```powershell
  streamlit run src/mmr/dashboard/app.py
  ```
- **Automated tests:**
  ```powershell
  python -m pytest -v
  ```
- **Evaluation harness:**
  ```powershell
  python -m mmr.evaluate
  ```

## Privacy and Cost Notes

- **Policy-level privacy routing only:** Queries containing detected personal data are routed to the privacy-designated model along with a visible warning. Free-tier hosts may retain or train on prompts, so no free-tier model should be treated as private or used with real personal data.
- **Redacted storage:** Raw detected PII is redacted before writing to SQLite request logs.
- **Simulated cost:** Cost values are simulated from token counts and illustrative reference prices in `config.yaml`; any cost field returned by the upstream API is stored separately.

## Repository Structure

- `.streamlit/` — Streamlit theme and client configuration
- `data/` — Evaluation query dataset and local database files
- `docs/` — Project abstract and design documentation
- `reports/` — Evaluation summaries and project reports
- `results/` — Live evaluation outputs and metrics
- `src/` — Application source code, routing engine, API, and dashboard
- `tests/` — Automated tests

## Project Status

Under development.

## Team and Supervisor

- **Team:** T03 (Section 10)
- **Supervisor:** Lakshmi Prasanna

| S.No | Name | Roll / ID Number |
| :--- | :--- | :--- |
| 1 | Bhargav | 2520090169 |
| 2 | Tarun | 2520090020 |
| 3 | Hanish | 2520090107 |

**Course & Institution:** Generative AI and AI Platform Engineering (25CS2207E) — Koneru Lakshmaiah Education Foundation (KLH University), Dept. of CS&IT (II B.Tech, Academic Year 2026–2027)

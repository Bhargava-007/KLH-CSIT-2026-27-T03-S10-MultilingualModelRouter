# Multilingual Helpdesk Model Router Based on Cost, Latency and Privacy

Modern enterprise helpdesks process multilingual support queries that vary widely in linguistic complexity, latency sensitivity, and data privacy requirements. Sending every request to a single large language model increases API cost, raises response latency, and risks unnecessary exposure of sensitive user information. This project is designed to implement a multilingual helpdesk model router supporting English, Telugu, and Hindi that evaluates each incoming query and routes it across small and large models via the OpenRouter API according to configurable cost, latency, and privacy policies.

## Key Features

- Multilingual query handling designed for English, Telugu, and Hindi helpdesk inputs.
- Automated detection of personally identifiable information (PII) using regex patterns for Indian phone numbers, Indian ID formats, e-mail addresses, and account numbers.
- Policy-driven model selection balancing inference cost, response latency, and privacy constraints.
- Automatic fallback routing when a primary model call fails or is unavailable.
- Plain-language routing explanations and persistent SQLite logging for every decision.
- Interactive Streamlit dashboard for inspecting routing behavior, cost, and latency logs.

## How It Works

1. **Language Detection:** Identify the language of the incoming helpdesk query using `langdetect`.
2. **Sensitive-Data Detection:** Scan the query with regex rules for PII (Indian phone/ID formats, e-mail addresses, account numbers).
3. **Complexity Estimate:** Estimate query complexity to determine whether a small or large model is appropriate.
4. **Policy Engine:** Combine language, privacy, cost, and latency constraints to select the target model tier.
5. **Model Call with Fallback:** Invoke the selected OpenRouter model and fall back to an alternate model if the call fails.
6. **Plain-Language Explanation:** Generate a concise, human-readable explanation for why the chosen model was selected.
7. **Logged Decision:** Record the routing decision, metadata, latency, and cost metrics in SQLite.

## Tech Stack

- **Language:** Python 3.10+
- **API & Server:** FastAPI, Uvicorn
- **LLM Gateway:** OpenRouter API (small and large models)
- **Language Detection:** `langdetect`
- **PII Detection:** Regex-based rules (Indian phone/ID formats, e-mail, account numbers)
- **Storage & Logging:** SQLite
- **Dashboard:** Streamlit
- **Evaluation:** Google Colab

## Repository Structure

- `data/` — Multilingual helpdesk evaluation prompts and dataset files
- `docs/` — Project abstract and design documentation
- `reports/` — Evaluation summaries and project reports
- `results/` — Logged outputs, metrics, and evaluation artifacts
- `src/` — Application source code, routing engine, and dashboard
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

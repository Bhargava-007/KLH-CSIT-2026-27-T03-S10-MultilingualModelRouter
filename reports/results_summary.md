# Live Evaluation Summary

## Method

The evaluation ran sequentially in live mode (`MMR_MODE=live`) using the `router` strategy across all 30 synthetic queries in `data/eval_queries.csv` (12 simple, 10 complex, 8 sensitive across multiple languages), resuming from `data/eval_cache.db` with `expected_completion_tokens: 800` and `timeout_seconds: 45`. Results were written to `results/eval_summary.json`, `results/eval_summary.csv`, and `results/eval_rows.csv`. Local and remote OpenRouter quota counters matched at `39/50` after the run.

## Per-Tier Summary (Measured)

| Tier | Model | Queries | Fallbacks | Avg Latency (ms) | Median Latency (ms) | Prompt Tokens | Completion Tokens | Total Tokens | Simulated Cost (USD) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | `nvidia/nemotron-3.5-lightning:free` | 19 | 0 | 6841.11 | 6210.00 | 650 | 13485 | 14135 | 0.00274250 |
| `large` | `nvidia/nemotron-3-ultra-550b-a55b:free` | 11 | 4 | 28435.73 | 24189.00 | 564 | 8021 | 8585 | 0.01792820 |
| **Total (`router`)** | **Combined** | **30** | **4** | **14759.13** | — | **1214** | **21506** | **22720** | **0.02067070** |

- **Status:** `30` completed, `0` failed, `0` empty answers (`finish_reason` / truncation not recorded).
- **Sensitive queries:** `8` of `8` (`1.0`) answered by the privacy-designated model (`nvidia/nemotron-3.5-lightning:free`).
- **Average simulated cost (`router`):** `0.00068902` USD per query.

## Fallback Cases

Four queries (`13.33%`) fell back from `nvidia/nemotron-3.5-lightning:free` to `nvidia/nemotron-3-ultra-550b-a55b:free` and succeeded:

| Query | Category | Total Latency (ms) | Total Tokens | Simulated Cost (USD) |
| :--- | :--- | ---: | ---: | ---: |
| `Q12` | `simple` | 58298 | 837 | 0.00177850 |
| `Q18` | `complex` | 23121 | 550 | 0.00112670 |
| `Q21` | `complex` | 27261 | 867 | 0.00179350 |
| `Q22` | `complex` | 35060 | 874 | 0.00179700 |

## Estimated Comparison (Simulated Estimate)

Computed from the `router` rows' logged prompt and completion tokens repriced with each model's reference prices in `config.yaml` (no latency or quality values):

| Strategy | Estimated Total Simulated Cost (USD) | Estimated Average Simulated Cost (USD) |
| :--- | ---: | ---: |
| `always-small (simulated estimate)` | 0.00438618 | 0.00014621 |
| `always-large (simulated estimate)` | 0.0479202 | 0.00159734 |

## Script Output

Computed directly from `results/eval_rows.csv` and `results/eval_summary.json`:

```text
=== TIER SUMMARY ===
tier=small n=19 fb=0 avg_lat=6841.11 med_lat=6210.00 avg_tok=743.95 ptok=650 ctok=13485 tot_tok=14135 sim_cost=0.00274250
tier=large n=11 fb=4 avg_lat=28435.73 med_lat=24189.00 avg_tok=780.45 ptok=564 ctok=8021 tot_tok=8585 sim_cost=0.01792820
=== FALLBACKS ===
Q12 simple nvidia/nemotron-3.5-lightning:free -> nvidia/nemotron-3-ultra-550b-a55b:free lat_ms=58298 tokens=837 sim_cost=0.0017785
Q18 complex nvidia/nemotron-3.5-lightning:free -> nvidia/nemotron-3-ultra-550b-a55b:free lat_ms=23121 tokens=550 sim_cost=0.0011267
Q21 complex nvidia/nemotron-3.5-lightning:free -> nvidia/nemotron-3-ultra-550b-a55b:free lat_ms=27261 tokens=867 sim_cost=0.0017935
Q22 complex nvidia/nemotron-3.5-lightning:free -> nvidia/nemotron-3-ultra-550b-a55b:free lat_ms=35060 tokens=874 sim_cost=0.001797
```

## Limitations

- Free-tier models only; free hosts may retain or train on prompts, so no tier is private.
- Privacy is policy-level routing to the privacy-designated model plus a visible warning and redacted local logging.
- Cost figures are simulated from reference prices; actual billed cost on free-tier models is `0`.
- Latency is high on free models (large model median `24189.00` ms, about 24 s).
- The small model is a reasoning model and most answers reach the 800-token cap, so live answers are often cut off.
- `always-small` and `always-large` figures are simulated estimates repriced from the router's logged tokens, not live measurements.
- The evaluation uses 30 synthetic queries across multiple languages and does not assess answer quality or multilingual quality.
- The default configuration does not trigger the cost cap; to demonstrate the latency rule, lower `max_latency_ms` in Settings below the large model's expected latency.

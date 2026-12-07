# <img src="docs/logo.svg" width="32" height="32" align="center" alt="FinPulse logo" /> FinPulse — NatWest Segment Risk Intelligence

**Retail banking segment risk forecasting and stress-testing dashboard** that tracks a composite Financial Health Score (FHS) across 8 customer segments, runs 30-day seasonal damped Holt-Winters forecasts under interactive balance-shock scenarios, flags deteriorating segments, and generates intervention plans via a cross-provider LLM failover chain. Built to pair an interactive full-stack dashboard with reproducible, leakage-audited ML evaluation and rolling-origin backtesting.

**Stack:** Python 3.14 · Flask · Gunicorn · NumPy / Pandas / SciPy · statsmodels · scikit-learn · Chart.js · Google Gemini & Groq APIs · Docker · Render

> **Live Demo:** https://finpulse-natwest.onrender.com *(Render free tier — first load after idle takes ~30–60s while the instance wakes up).*
>
> **Synthetic Data Notice:** All customer balance trajectories (`1,000` customers × `730` days = `730,000` rows across `8` segments) are **100% synthetic** (`src/customer_generator.py`, `seed=42`) — not real customer or NatWest data.

**Docs:** [Evaluation & Methodology](docs/EVALUATION.md) · [Developer Guide](docs/DEVELOPER_GUIDE.md) · [Reproducibility Index](docs/REPRODUCIBILITY.md)

![FinPulse dashboard overview showing portfolio KPIs and 8-segment FHS risk matrix](docs/dashboard-overview.png)

<details>
<summary><strong>Preview: +25% Balance Shock — 30-Day Forecast Studio &amp; Live GenAI Alert</strong></summary>

![30-day seasonal Holt-Winters forecast and expanded Gemini intervention alert at +25% balance shock](docs/dashboard-forecast-alerts.png)

</details>

---

## Architecture

```text
                    ┌─────────────────────────────────────┐
                    │         Browser (Frontend)          │
                    │  HTML5 + CSS3 + JS + Chart.js       │
                    └──────────────┬──────────────────────┘
                                   │ HTTP / JSON
                    ┌──────────────▼──────────────────────┐
                    │       Flask API Server              │
                    │       (src/api_server.py)           │
                    │  /health · precomputed baseline     │
                    │  lazy CSV load · input validation   │
                    └──┬──────┬──────┬──────┬─────────────┘
                       │      │      │      │
          ┌────────────▼┐ ┌───▼────┐ ┌▼─────┐ ┌▼──────────────┐
          │ Vectorized  │ │Forecast│ │Anomaly│ │ LLM Explainer │
          │ FHS Engine  │ │ Engine │ │Detect.│ │Gemini ⇄ Groq  │
          │ (math/stats)│ │(HW m=30│ │       │ │ + timeouts    │
          │             │ │ 180d)  │ │       │ │ + fallback    │
          └──────┬──────┘ └───┬────┘ └┬─────┘ └┬──────────────┘
                 │            │       │        │
          ┌──────▼────────────▼───────▼────────▼──┐
          │   Offline Evaluation & Precompute     │
          │ src/ml_pipeline.py & src/benchmark.py │
          └──────────────────┬────────────────────┘
                             │
          ┌──────────────────▼────────────────────┐
          │        data/historical.csv             │
          │  730,000 synthetic rows (seed=42)     │
          └────────────────────────────────────────┘
```

---

## Quick Start

**Prerequisites:** Python 3.14 (matches Render's Python 3.14 runtime; CI also tests 3.15). Node.js (optional) runs the frontend retry semantics test.

**Optional LLM Keys:** Copy [.env.example](.env.example) to `.env` and add `GEMINI_API_KEY` or `GROQ_API_KEY` for live GenAI explanations. API keys are optional — without them, `/api/alerts` serves deterministic offline fallback plans and tags them as `fallback_used: true` in both JSON and the UI.

```bash
# 1. Virtual environment & dependencies
python -m venv .venv
.venv\Scripts\activate        # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# 2. Generate synthetic CSV (~5–8s; only needed for stress-shock scenarios shock > 0)
python src/customer_generator.py --seed 42

# 3. Run local dashboard server (http://127.0.0.1:5000; set OPEN_BROWSER=1 to auto-open)
python src/api_server.py
```

**Run tests** *(offline; no API keys required)*:
```bash
pytest tests/ -v                    # 49 passed, 1 skipped on fresh clone (50 passed after ml_pipeline.py)
node tests/test_retry_semantics.mjs # verifies 202/408/429/5xx/network retry vs 4xx fail-fast + HTML escaping
```

**Reproduce offline evaluations (optional):**
```bash
# Regenerate features.csv, ML audits, 23-origin backtests, and baseline_cache.json (~2.5–5 min)
python src/ml_pipeline.py

# Re-run scalar vs vectorized customer-sampling benchmark (~13 min; rewrites wall-clock timings)
python src/benchmark.py
```

**Docker:**
```bash
docker build -t finpulse .
docker run -p 10000:10000 finpulse
```

---

## Measured Results Summary

Full methodology, feature-by-feature leakage audit, confidence intervals, and per-segment tables live in [docs/EVALUATION.md](docs/EVALUATION.md) and [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

### 1. Risk Classification Audit (`classification_report.json`)
- **Leakage Discovery:** The original 11-feature classifier (`95.5%–97.5%`) used features from the same 730-day window that directly define FHS (`bal_trend`, `income_regularity`, `vel_mean`/`bal_mean`, `pct_negative_days`, `fhs_std`). A deterministic FHS formula threshold rule achieves **`96.0%`** `[93.5%, 98.5%]` accuracy on the same split — proving the original classifier reproduced a rule.
- **Rebuilt Audited Evaluation (Year 1 → Year 2 non-overlapping split, customer-disjoint, direct formula features removed):**
  - Majority Class: `58.5%` acc / `0.246` macro-F1
  - Year-1 FHS Threshold Rule: `66.0%` acc / `0.645` macro-F1
  - Logistic Regression: `76.0%` acc / `0.688` macro-F1
  - Random Forest: `76.5%` `[70.5%, 82.5%]` acc / `0.709` macro-F1 (`78.1%` 5-fold customer CV)
- **Genuine Forward Prediction (`Next-30-Day FHS Decline <= -2.0`, unseen customers & future time):**
  - Majority Class: `84.2%` acc / `0.457` macro-F1
  - Mean-Reversion Rule (`fhs_now - train_seg_mean`): `0.640` ROC-AUC / `0.548` macro-F1
  - Logistic Regression: `0.790` ROC-AUC / `0.511` macro-F1
  - Random Forest: `0.846` `[0.817, 0.872]` ROC-AUC / `0.682` macro-F1
  - *Disjoint 180-day check (zero overlapping days per row):* Mean-reversion rule (`0.806` AUC) outperforms RF (`0.722` AUC) because synthetic daily shocks are i.i.d. (`p = 0.0027/day`). *(Customers are strictly disjoint; train label calendars `t <= 390` ending day `570` and test label calendars `t >= 420` overlap on days `[420, 570)`.)*

### 2. Rolling-Origin Forecast Backtest (`forecast_metrics.json`)
Evaluated across **23 expanding forecast origins** (`horizon = 30d`, `551`-day FHS series built with `30/125` deterministic customers/segment and an inclusive `181`-point rolling FHS window `end_date - 180d .. end_date`):
- **Live Production Model — Seasonal Damped Holt-Winters (`180d` history, `m=30`):** Beats Naive on **`8/8`** segments (`+20.3%` mean per-segment MAE / `+21.4%` pooled mean MAE; mean MAE `0.630`, mean MAPE `0.90%`) and beats 30-day Seasonal-Naive on **`6/8`** segments (losing at 30d to Seasonal-Naive on `Retirees` and `Young Professionals`). Uncertainty bands use `1.96 × σ × √t` on first-difference volatility with a continuous floor `σ = max(std(diff), 0.5)` (yielding `0` forecast alerts at baseline `shock=0`; stress shocks trigger `WARNING`/`CRITICAL` alerts dynamically). **Where it loses:** at short **`1–7` day horizons (`h=1..7`)**, Naive persistence beats live HW-180d on **`4/8`** segments (`IT Salaried`, `Govt/PSU`, `Retirees`, `Young Professionals`) where daily noise dominates seasonal drift.
- **Expanding-History Seasonal Holt-Winters (`m=30`, damped):** Beats Naive `8/8` (`+25.6%` mean per-segment MAE / `+27.2%` pooled mean MAE; mean MAE `0.583`, `0.85%` MAPE) and 30d Seasonal-Naive `8/8`.
- **Legacy 45-day unseasonal Holt (`trend="add", seasonal=None`):** Lost `0/8` vs Naive (`-31.3%` mean per-segment MAE / `-32.2%` pooled mean MAE) because day-1 salary / day-2 rent cashflows induce a 30-day cycle that linear trend overshoots.

### 3. Customer Sampling & Vectorization (`sampling_benchmark.json`)
Measured on the live `180d` configuration (`181`-point inclusive rolling FHS window) comparing `30` sampled vs `125` full customers/segment:
- **Heatmap:** Scalar sampling gives **`3.16×`** speedup (`2.994s -> 0.947s`, FHS MAE `0.33` pts, `8/8` tier match). Vectorizing drops 30c heatmap to `0.278s` (`0.284s` for all 125c).
- **Forecasting (`180d`, `m=30`):** Scalar sampling gives **`7.71×`** speedup (`676.59s -> 87.70s`, forecast MAE `0.65` pts). Vectorizing FHS across customers yields an additional **`17.60×`** speedup (`87.70s -> 4.98s` for 30c; `5.75s` for all 125c) with `0.00` numerical parity diff. *(Committed `sampling_benchmark.json` predates the continuous `0.5` uncertainty floor fix, so its alert fields still list `["Daily Wage"]`; under the continuous floor, `shock=0` yields `0` alerts on both `30c` and `125c` — still an exact match.)*

### 4. Cold-Start & Reliability Engineering
- **Instant Cold Start:** Baseline (`shock=0`) heatmap and forecasts hydrate immediately from precomputed `model_results/baseline_cache.json` (`54.6 KiB` / `55.9 KB`) without loading the `26.3 MiB` (`27.6 MB`) CSV at startup.
- **Lazy Loading, Single-Flight Cache & Health Check:** `data/historical.csv` (`*.csv` gitignored; deterministically generated in ~`5–8s`, hardware-dependent, from `seed=42` on Render/Docker if absent) loads on demand only for `shock > 0`. Concurrent `shock > 0` polls share a single background job via a bounded `ThreadPoolExecutor` (`max_workers=2`) and LRU cache (`shock=0` pinned; returns `503` if the CSV is absent for `shock > 0`). `/health` and `/api/health` respond immediately.
- **LLM Failover & Safety:** Multi-provider failover (`Gemini -> Groq -> Gemini alias -> Groq LTS -> curated fallback`) with explicit timeouts (`10s` default via `LLM_TIMEOUT_SECONDS`), placeholder-key filtering, additive `provider`/`model`/`fallback_used` fields on `/api/alerts` (badged in the UI), HTML escaping on API-sourced UI strings, strict query validation (`400` on invalid `shock`, JSON `404` on unknown `segment` or `/api/*` routes), and zero hardcoded API keys.

---

## Honest Limitations

1. **Synthetic Data Ceiling:** Customer profiles are parameterized by segment constants with i.i.d. daily expense shocks; real banking risk depends on unobserved life events, credit utilization, and macroeconomic regime shifts.
2. **Segment-Scale Signature:** Even after excluding direct FHS formula inputs, `vel_max`, `max_drawdown`, and `runway_mean` identify segment income scale (`eta^2 = 0.957`).
3. **Short-Horizon Forecast Trade-Off:** Seasonal Holt-Winters (`m=30`, `180d`) excels at 30-day monthly cycle forecasting (`8/8` vs Naive) but loses to Naive persistence at short `1–7` day horizons on `4/8` segments (`IT Salaried`, `Govt/PSU`, `Retirees`, `Young Professionals`).
4. **Overdraft Proxy & Sampling Frozen for Parity:** Models a single checking balance trajectory rather than multi-product liabilities (`debt_ratio` proxies negative checking balance frequency and is `100.0` for `7/8` segments at baseline; `99.2` for `Daily Wage`, with `92/730,000` negative rows overall). Default `30/125` customer sampling and the `181`-point inclusive rolling FHS window are kept frozen to preserve exact reproducibility with committed backtest artifacts (once vectorized, full `125/125` adds `+6 ms` for heatmap and `+0.76s` for forecasting).

---

*Built for NatWest Code for Purpose Hackathon 2026 · Apache License 2.0*

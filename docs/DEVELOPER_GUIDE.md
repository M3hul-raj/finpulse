# FinPulse — Developer Guide & Knowledge Base

> **Purpose**: Reference documentation for the FinPulse codebase, covering root configuration, backend modules, frontend architecture, tests, and data flow.

---

## Part 1: Full File-by-File Breakdown

### Root, Docs & Scripts Files

| File | Purpose |
|---|---|
| `README.md` | Project overview, stack, live Render URL, synthetic data notice, architecture diagram, Quick Start, Docker instructions, measured results summary, and limitations. |
| `requirements.txt` | Pinned (`==`) Python dependencies with `python_version` markers (`< 3.15` vs `>= 3.15`): Flask, flask-cors, NumPy, Pandas, SciPy, scikit-learn, statsmodels, google-genai, groq, python-dotenv, gunicorn, pytest. |
| `start.sh` | Render deployment entrypoint. Creates `data/` dir, generates `data/historical.csv` if missing, launches `gunicorn src.api_server:app` with 1 worker + 4 threads (`--timeout 120`). |
| `Dockerfile` & `.dockerignore` | Container image (`python:3.14-slim`): installs dependencies, copies `src/`, `frontend/`, `model_results/`, and `start.sh`, pre-generates `data/historical.csv` (`--seed 42`), runs as non-root `appuser` with `/health` healthcheck. |
| `.gitignore` | Ignores `.env`, `venv/`, `.venv/`, `__pycache__/`, `*.csv`, IDE folders, `.pytest_cache/`, etc. |
| `.env.example` | Optional API key and tuning template (`GEMINI_API_KEY`, `GROQ_API_KEY`, `LLM_TIMEOUT_SECONDS`, `HOST`, `PORT`, `OPEN_BROWSER`). Notes curated offline fallback when keys are absent. |
| `LICENSE` | Apache License 2.0 — full standard text. |
| `.github/workflows/tests.yml` | GitHub Actions CI workflow on `push`/`pull_request` to `main`: runs Python `3.14` and `3.15` matrix (`git grep` secret scan + `pytest tests/ -v`), followed by a `docker` job building `Dockerfile`. |
| `docs/DEVELOPER_GUIDE.md` | This reference guide covering architecture, modules, frontend, tests, and data flow. |
| `docs/EVALUATION.md` | Full leakage audit, Year-1 → Year-2 rebuild, forward decline tasks, 23-origin backtests, sampling benchmark, and statistical tests. |
| `docs/REPRODUCIBILITY.md` | Claim-to-command verification index with OS-agnostic commands. |
| `docs/logo.svg` | Brand pulse icon SVG (matches the inline navbar/favicon mark in `frontend/index.html`) used in `README.md`. |
| `docs/dashboard-*.png` | HiDPI (`2×` Retina) README screenshots (`dashboard-overview.png` at `0%` baseline, `dashboard-forecast-alerts.png` at `+25%` balance shock). |
| `scripts/record_demo.py` | Offline Playwright helper to capture a dashboard walkthrough video into `demo/` (uses bundled Chromium by default or `CHROME_PATH` env override; `playwright` is not a runtime dependency; legacy `demo/finpulse_demo.webm` was removed from git). |

---

### Backend: `src/` (8 Python modules + `__init__.py`)

#### `customer_generator.py` — Synthetic Data Engine
- **What it does**: Generates 730,000 rows of daily balance data for 1,000 customers across 8 banking segments (`seed=42` default).
- **How it works**:
  - 8 segments, each with unique financial profiles (income mean, expense ratio, income stability).
  - 125 customers per segment × 730 days (2 years) = 730,000 rows.
  - Simulates monthly salary (1st), rent/EMI (2nd), weekly groceries (Fridays), daily expenses, weekend spending, and i.i.d. random shocks (`p = 0.0027/day`).
- **Output**: `data/historical.csv` with columns: `date`, `balance`, `customer_id`, `segment`.

#### `fhs_calculator.py` — Financial Health Score Engine
- **What it does**: Computes a 0–100 Financial Health Score for each customer/segment.
- **The FHS Formula**:
  ```
  FHS = 0.4 × Balance Trend + 0.3 × Income Regularity + 0.2 × Spending Volatility + 0.1 × Debt Ratio
  ```
- **4 sub-scores** (each 0–100):
  - `compute_balance_trend()` — linear regression slope of balance over time.
  - `compute_income_regularity()` — coefficient of variation of monthly balance deltas (evaluated prior to the final 30 days when `len > 60`).
  - `compute_spending_volatility()` — standard deviation of daily balance changes relative to mean balance.
  - `compute_debt_ratio()` — percentage of days in negative checking balance.
- **Risk labels**: `< 35 = RED` · `35–59 = AMBER` · `>= 60 = GREEN` (classifier uses separate severity bands `< 60 / 60-74.99 / >= 75`).
- **Performance**: Vectorized `compute_fhs_matrix()` + deterministic sampling (`30/125` customers via `zlib.crc32` seeding).

#### `forecaster.py` — Time-Series Forecasting Engine
- **What it does**: Forecasts FHS 30 days into the future for each segment.
- **Algorithm**: Production fits seasonal damped Holt-Winters (`trend="add", damped_trend=True, seasonal="add", seasonal_periods=30`) on a `180d` history series built from an inclusive `181`-point rolling FHS window (`end_date - 180d .. end_date`) over `30/125` deterministically sampled customers/segment (falling back to damped Holt -> SES + linear slope -> linear / persistence for `< 60` points or fit failures). Full 23-origin backtests in `ml_pipeline.py` show `8/8` wins vs Naive at 30d (`+20.3%` mean per-segment MAE / `+21.4%` pooled mean MAE), while Naive wins at `1–7` day short horizons on `4/8` segments.
- **Measured performance (`src/benchmark.py`)**:
  - Scalar customer sampling (`30` vs `125` customers/segment): `3.16×` heatmap speedup (`2.994s -> 0.947s`), `7.71×` `180d` forecast speedup (`676.59s -> 87.70s`).
  - Vectorized `compute_fhs_matrix()`: `17.60×` `180d` forecast speedup over scalar 30c (`87.70s -> 4.98s` for 30c; `5.75s` for full 125c) with `0.00` numerical diff.
- **Output per segment**: `{ds, yhat, yhat_lower, yhat_upper}` — point forecast + random-walk 95% uncertainty band (`1.96 * sigma * sqrt(t)` where `sigma = max(std(diff(series)), 0.5)`, a continuous floor replacing the former `< 0.5 -> 2.0` jump). At baseline (`shock=0`), zero segments trigger forecast alerts under this continuous floor.

#### `anomaly.py` — Alert Detection Engine
- **What it does**: Scans 30-day forecast results and flags at-risk segments.
- **Trigger conditions**:
  - `yhat_lower < 35` at any point in the 30-day forecast → `CRITICAL`.
  - `fhs_day30 < fhs_day1 - 1.0` (FHS declining by > 1.0 point over the 30-day forecast) → `WARNING` (when `min_lower >= 35`).
- **Output**: List of alert dicts sorted by `min_lower` ascending.

#### `llm_explainer.py` — GenAI Intervention Engine
- **What it does**: Generates actionable 1–2 sentence intervention plans for flagged segments.
- **Quality-first cross-provider waterfall** (automatic failover):
  1. **Google Gemini** (`gemini-3.5-flash-lite`) — Tier 1 primary model.
  2. **Groq LPU** (`openai/gpt-oss-120b`) — Tier 2 cross-provider fallback.
  3. **Google Gemini** (`gemini-flash-lite-latest`) — Tier 3 Google alias fallback.
  4. **Groq LPU** (`llama-3.1-8b-instant`) — Tier 4 Groq LTS fallback.
  5. **Curated fallback** — deterministic segment-specific responses (`FALLBACK_RESPONSES`, 8 segments covered + generic fallback).
- **Resilience**: Enforces explicit HTTP timeouts (`10s` default via `LLM_TIMEOUT_SECONDS`), filters blank/placeholder API keys before client calls, validates alert payloads, and exposes `explain_all_alerts_with_meta()` so `/api/alerts` can return `provider`, `model`, and `fallback_used` metadata (while preserving `explain_all_alerts()` returning `dict[str, str]`).

#### `ml_pipeline.py` — Classification, Backtesting & Precomputation Pipeline
- **What it does**: Extracts customer-level features (`1,000` customers), performs the same-window leakage audit, evaluates customer-grouped Year-1 → Year-2 non-formula `risk_tier` classifiers (`800` train / `200` test, excluding `8` of the `11` original features plus `_fhs_mean` — with `fhs_mean` also listed defensively in `excluded_label_defining_features` — and keeping `vel_max`, `max_drawdown`, `runway_mean`), evaluates forward 30-day and per-row disjoint 180-day FHS decline prediction, runs ANOVA/Spearman tests, performs K-Means + PCA clustering, runs 23-origin rolling-origin forecast backtests, and precomputes the baseline API cache.
- **Outputs**: `model_results/classification_report.json`, `model_results/forecast_metrics.json`, `model_results/clustering.json`, `model_results/statistical_tests.json`, `model_results/baseline_cache.json`, and `model_results/features.csv` (`*.csv` gitignored).

#### `benchmark.py` — Sampling & Vectorization Benchmark
- **What it does**: Compares scalar vs vectorized implementations and `30` vs `125` customers/segment on heatmap and `180d` forecasting runtime and accuracy.
- **Output**: `model_results/sampling_benchmark.json`.

#### `api_server.py` — Flask REST API
- **What it does**: Wraps core modules into a REST API and serves the static frontend (`frontend/`).
- **Key endpoints**:
  | Endpoint | Response | Notes |
  |---|---|---|
  | `GET /health`, `GET /api/health` | Status, `synthetic_data`, `baseline_ready`, `csv_present`, `raw_data_loaded` | **Instant** — zero CSV read (Render health check) |
  | `GET /api/segments` | JSON array of 8 segment names | **Instant** — hardcoded, no CSV read |
  | `GET /api/portfolio?shock=N` | KPI counts (`critical`/`warning`/`healthy`) | Instant for `shock=0`; `202` while computing `shock > 0` |
  | `GET /api/heatmap?shock=N` | FHS + subscores + risk label per segment | Instant for `shock=0`; `202` while computing `shock > 0` |
  | `GET /api/forecast?segment=X&shock=N` | Historical + 30-day forecast data | Validates `segment` (`404`); `202` while computing `shock > 0` |
  | `GET /api/alerts?shock=N` | Alert list with AI/fallback explanations, `provider`, `model`, `fallback_used`, & actions | Caches payloads per `shock` (`[]` at `shock=0` under continuous `0.5` floor) |
  | `GET /api/model-metrics` | Contents of `model_results/*.json` | Powers Model Performance tabs |
- **Architecture patterns**:
  - **Precomputed baseline startup**: `_load_precomputed_baseline()` hydrates `heatmap_0` and `forecasts_0` synchronously at import time from `model_results/baseline_cache.json` (`54.6 KiB` / `55.9 KB`).
  - **Lazy CSV loading**: `data/historical.csv` (`26.3 MiB` / `27.6 MB`) loads on demand only when computing `shock > 0` scenarios. If missing for `shock > 0`, returns HTTP `503` JSON instead of hanging on `202`.
  - **Single-flight `202`, bounded LRU cache & validation**: Uncached `shock > 0` jobs run at most once concurrently (`_in_flight` guard) on a bounded `ThreadPoolExecutor(max_workers=2)` while returning HTTP `202`. Non-baseline entries are LRU-capped (`MAX_SHOCK_CACHE_ENTRIES = 6` per prefix) with `shock=0` pinned. Invalid `shock` returns `400`; unknown `segment` or unknown `/api/*` paths return JSON `404`.
  - **Shock simulation**: `_apply_shock()` reduces balances by `shock%` of `abs(balance)` (so overdrafted negative balances deepen rather than shrink) over the inclusive trailing 30-day cutoff (`31` daily points, aligned with `fhs_calculator.py`'s `< cutoff` rule).
  - **Local CLI entrypoint**: `python src/api_server.py` defaults to `127.0.0.1:5000` (configurable via `HOST`/`PORT` env vars); set `OPEN_BROWSER=1` to auto-open a browser tab.

---

### Frontend: `frontend/` (3 files)

#### `index.html` — Dashboard Shell
- **Structure**: Top navigation header (`.top-nav`), top Scenario Stress Toolbar (`#shockSlider` + `0% / +10% / +25% / +35%` preset buttons), and 5 `<main>` sections:
  1. Portfolio Overview (4 KPI cards)
  2. Segment Risk Overview (8×4 heatmap matrix table, inline FHS formula & risk legends, and Scenario Impact Analysis comparison)
  3. 30-Day Forecast Studio (Chart.js canvas + 4 KPI sub-cards + text summary)
  4. Early Warning Alerts & Interventions (expandable alert cards with GenAI/fallback plan and recommended action)
  5. Model Performance & Validation (4 tabs: Classification, Forecasting, Clustering, Statistics)
- **SEO**: `<title>`, `<meta description>`, semantic HTML5 (`<main>`, `<header>`, `<footer>`, `<section>`).
- **Dependencies**: Chart.js `4.4.4` + chartjs-adapter-date-fns `3.0.0` (CDN, pinned versions).

#### `css/styles.css` — Design System
- **Theme system**: `:root` dark palette with 41 CSS design tokens (`--bg-*`, `--accent-*`, `--risk-*`, `--text-*`, `--border-*`, `--radius-*`, `--transition-*`).
- **Typography**: Inter (UI text) + JetBrains Mono (numbers/data).
- **Responsive**: 3 `@media` breakpoints (`1100px`, `1024px`, `768px`).

#### `js/app.js` — Application Logic
- **State management**: Single `state` object (`shock`, `selectedSegment`, `segments`, `chart`, `forecastLoaded`, `baselineHeatmap`, retry counters).
- **Data loading**: `fetchJSONWithRetry()` retries `202`, `408`, `429`, all `5xx`, and network errors (`maxRetries = 90`, `delay = 2500ms`), and fails fast on other `4xx` responses (`400`/`401`/`403`/`404`/`422`).
- **Safety & transparency**: `escapeHTML()` sanitizes all API-sourced strings inserted into `innerHTML` (including LLM outputs); alert cards badge live provider/model vs deterministic offline fallback (`fallback_used`).
- **Chart.js config**:
  - 4 datasets: Historical FHS, Uncertainty Band (95% CI upper), `_fcLower`, and Holt-Winters Forecast line.
  - Unified X-axis alignment with `null` padding across historical and forecast dates.
  - Custom plugin `thresholdLines`: draws dashed horizontal lines at FHS `35` (`Critical threshold (35)`) and `60` (`Healthy threshold (60)`).
  - Tooltip: `mode: 'nearest'`, `intersect: true`.
- **Interactions**: heatmap matrix row clicks (`.matrix-row`) → update forecast & scroll to `#forecastSection`, segment dropdown (`#segmentSelect`), debounced shock slider (`400ms`), and 4 Model Performance tabs.

---

### Tests: `tests/`

See [EVALUATION.md](EVALUATION.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for audited ML metrics, rolling-origin forecast backtests, and verified claim-to-command mappings.

#### Automated Pytest & Node Test Suites (`tests/test_core.py`, `tests/test_llm_failover.py`, `tests/test_api_reliability.py`, `tests/test_evaluation.py`, `tests/test_retry_semantics.mjs`)
- **Self-contained**: Core tests generate deterministic synthetic data internally (`seed=42`); LLM tests mock external Gemini/Groq SDK calls; `test_retry_semantics.mjs` exercises `fetchJSONWithRetry()` and `escapeHTML()` directly from `frontend/js/app.js`.
- **Counts**: `49 passed, 1 skipped` on a fresh clone (`test_features_csv_exists` skips until `ml_pipeline.py` generates `model_results/features.csv`); `50 passed` after running `ml_pipeline.py`.
- **Run**: `pytest tests/ -v` and `node tests/test_retry_semantics.mjs` from project root.

---

## Part 2: Data Flow Diagram

```text
User opens browser
  │
  ▼
index.html loads → app.js init()
  │
  ├─ GET /api/segments ──────────────► Hardcoded list (instant)
  │   └─ Populates <select> dropdown
  │
  ├─ GET /api/heatmap?shock=0 ───────► Precomputed baseline_cache.json (instant)
  │   └─ Renders 8×4 heatmap matrix     (shock > 0: lazy CSV + compute_segment_fhs)
  │
  ├─ GET /api/portfolio?shock=0 ─────► Same heatmap data → counts RED/AMBER/GREEN
  │   └─ Animates 4 KPI counters
  │
  ├─ GET /api/forecast?segment=X ────► Precomputed baseline_cache.json (instant)
  │   └─ Renders Chart.js canvas        (shock > 0: build_daily_fhs_series + forecast_segment)
  │       + 4 forecast KPI cards + text summary
  │
  ├─ GET /api/alerts?shock=0 ────────► anomaly.detect_anomalies()
  │   └─ Renders alert cards              + llm_explainer.explain_all_alerts_with_meta()
  │       with live/fallback badge        (cached per shock; [] at baseline)
  │
  └─ GET /api/model-metrics ─────────► Reads model_results/*.json
      └─ Renders 4 validation tabs
```

**Shock scenarios**: Selecting a preset or moving `#shockSlider` re-calls `/api/portfolio`, `/api/heatmap`, `/api/forecast`, and `/api/alerts` with `?shock=N`. The API lazy-loads `data/historical.csv`, reduces balances in the last 30 days by `N%`, and computes in background threads while the frontend polls `202` responses.

---

## Part 3: Verified Reference

For strictly verified, reproducible statements backed by executable commands, see **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** and **[EVALUATION.md](EVALUATION.md)**.

### Technologies Used
`Python`, `Flask`, `NumPy`, `Pandas`, `SciPy`, `scikit-learn`, `statsmodels`, `Chart.js`, `HTML5/CSS3`, `JavaScript (ES6+)`, `Google Gemini API`, `Groq LPU API`, `REST APIs`, `Gunicorn`, `Docker`, `Render`, `Time-Series Backtesting`, `Exponential Smoothing`, `Anomaly Detection`, `Thread-Safe Caching`, `pytest`, `GitHub Actions`

"""
test_core.py
Unit tests for FinPulse core modules.

All tests are self-contained — no pre-generated CSV files required.
Run from project root: pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
import numpy as np
from customer_generator import generate_all_customers, SEGMENTS
from fhs_calculator import compute_fhs, get_risk_label, compute_segment_fhs
from anomaly import detect_anomalies


# ── Shared Fixture ────────────────────────────────────────────────────────────
# Generates 730K rows once per test session instead of per-test,
# and eliminates the dependency on data/historical.csv.

@pytest.fixture(scope="session")
def customer_data():
    """Generate full synthetic dataset once for the entire test session."""
    return generate_all_customers()


# ── customer_generator tests ──────────────────────────────────────────────────

def test_generated_data_shape(customer_data):
    """Generated data must have 730,000 rows and 4 columns."""
    assert customer_data.shape == (730000, 4), f"Expected (730000, 4), got {customer_data.shape}"


def test_generated_data_columns(customer_data):
    """Generated data must have correct column names."""
    assert set(customer_data.columns) == {"date", "balance", "customer_id", "segment"}


def test_all_segments_present(customer_data):
    """All 8 segments must be present in generated data."""
    assert set(customer_data["segment"].unique()) == set(SEGMENTS)


def test_segment_customer_counts(customer_data):
    """Each segment must have exactly 125 customers."""
    for seg in SEGMENTS:
        cust_count = customer_data[customer_data["segment"] == seg]["customer_id"].nunique()
        assert cust_count == 125, f"{seg} has {cust_count} customers, expected 125"


def test_generator_is_deterministic_across_repeated_calls():
    """generate_all_customers(seed=42) must be repeatable regardless of prior RNG calls."""
    np.random.seed(999)
    _ = np.random.random(10)
    df1 = generate_all_customers(seed=42)
    df2 = generate_all_customers(seed=42)
    assert df1.equals(df2)
    df3 = generate_all_customers(seed=99)
    assert not df1.equals(df3)


# ── fhs_calculator tests ──────────────────────────────────────────────────────

def test_fhs_range():
    """FHS score must always be between 0 and 100."""
    rng = np.random.default_rng(42)
    balances = pd.Series(rng.normal(50000, 10000, 730))
    score = compute_fhs(balances)
    assert 0 <= score <= 100, f"FHS out of range: {score}"


def test_fhs_handles_short_and_61_to_90_day_windows_without_nan():
    """compute_fhs must not return NaN on 61-90 day windows with a single monthly delta."""
    dates = pd.date_range("2024-01-01", periods=75, freq="D")
    balances = pd.Series(np.linspace(20000, 25000, 75), index=dates)
    score = compute_fhs(balances)
    assert not np.isnan(score)
    assert 0 <= score <= 100


def test_vectorized_fhs_matches_scalar_compute_fhs(customer_data):
    """Vectorized compute_fhs_matrix must match scalar compute_fhs exactly."""
    from fhs_calculator import compute_fhs_matrix
    sample = customer_data[customer_data["customer_id"] <= 20].pivot(
        index="date", columns="customer_id", values="balance"
    )
    sample.index = pd.to_datetime(sample.index)
    vec_vals, *_ = compute_fhs_matrix(sample.iloc[:180])
    sca_vals = np.array([compute_fhs(sample[c].iloc[:180]) for c in sample.columns])
    assert np.max(np.abs(vec_vals - sca_vals)) == 0.0


def test_fhs_negative_balance_penalized():
    """A series with mostly negative balances should score lower than positive."""
    rng = np.random.default_rng(42)
    good = pd.Series(np.abs(rng.normal(50000, 5000, 730)))
    bad  = pd.Series(-np.abs(rng.normal(50000, 5000, 730)))
    assert compute_fhs(good) > compute_fhs(bad)


def test_apply_shock_deepens_negative_balances():
    """Stress shock must reduce positive balances and deepen negative (overdraft) balances."""
    from api_server import _apply_shock

    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-10-01", "2024-12-30", "2024-12-30", "2024-12-30"]),
        "balance": [-1000.0, 1000.0, -1000.0, 0.0],
    })
    shocked = _apply_shock(df, 25)
    assert shocked["balance"].tolist() == [-1000.0, 750.0, -1250.0, 0.0]
    assert _apply_shock(df, 0)["balance"].tolist() == [-1000.0, 1000.0, -1000.0, 0.0]


def test_risk_labels():
    """Risk label thresholds: <35=RED, 35-59=AMBER, >=60=GREEN."""
    assert get_risk_label(0)   == "RED"
    assert get_risk_label(34)  == "RED"
    assert get_risk_label(35)  == "AMBER"
    assert get_risk_label(59)  == "AMBER"
    assert get_risk_label(60)  == "GREEN"
    assert get_risk_label(100) == "GREEN"


def test_segment_fhs_returns_all_segments(customer_data):
    """compute_segment_fhs must return a row for all 8 segments."""
    result = compute_segment_fhs(customer_data)
    assert len(result) == 8
    assert set(result["segment"]) == set(SEGMENTS)


def test_segment_fhs_columns(customer_data):
    """compute_segment_fhs output must have correct columns."""
    result = compute_segment_fhs(customer_data)
    expected = {"segment", "fhs", "risk_label", "balance_trend", "income_regularity", "spending_volatility", "debt_ratio"}
    assert expected.issubset(set(result.columns))


def test_subscores_variation_across_segments(customer_data):
    """Subscores must show meaningful differentiation across segments at baseline and under stress shocks."""
    from api_server import _apply_shock

    for shock in [0, 20, 30]:
        df_tested = _apply_shock(customer_data, shock) if shock > 0 else customer_data
        result = compute_segment_fhs(df_tested)
        for col in ["balance_trend", "income_regularity", "spending_volatility"]:
            distinct_vals = result[col].nunique()
            assert distinct_vals > 1, f"Subscore {col} at shock={shock}% has only {distinct_vals} distinct value(s) across 8 segments"
        # debt_ratio is bounded [0, 100] across all segments (evaluated on checking balance overdraft proxy)
        assert (result["debt_ratio"] >= 0).all() and (result["debt_ratio"] <= 100).all()


# ── anomaly tests ─────────────────────────────────────────────────────────────

def test_anomaly_detection_returns_list():
    """detect_anomalies must return a list."""
    mock_results = {
        "Test Segment": {
            "historical": pd.Series([30.0] * 100),
            "forecast": pd.DataFrame({
                "ds": pd.date_range("2025-01-01", periods=30),
                "yhat":       [30.0] * 30,
                "yhat_lower": [20.0] * 30,
                "yhat_upper": [40.0] * 30,
            })
        }
    }
    alerts = detect_anomalies(mock_results)
    assert isinstance(alerts, list)


def test_anomaly_flags_critical_segment():
    """Segment with yhat_lower < 35 must be flagged as CRITICAL."""
    mock_results = {
        "Critical Segment": {
            "historical": pd.Series([30.0] * 100),
            "forecast": pd.DataFrame({
                "ds": pd.date_range("2025-01-01", periods=30),
                "yhat":       [30.0] * 30,
                "yhat_lower": [20.0] * 30,
                "yhat_upper": [40.0] * 30,
            })
        }
    }
    alerts = detect_anomalies(mock_results)
    assert len(alerts) == 1
    assert alerts[0]["severity"] == "CRITICAL"


def test_healthy_segment_not_flagged():
    """Segment with high FHS and yhat_lower > 35 must not be flagged."""
    mock_results = {
        "Healthy Segment": {
            "historical": pd.Series([80.0] * 100),
            "forecast": pd.DataFrame({
                "ds": pd.date_range("2025-01-01", periods=30),
                "yhat":       [80.0] * 30,
                "yhat_lower": [75.0] * 30,
                "yhat_upper": [85.0] * 30,
            })
        }
    }
    alerts = detect_anomalies(mock_results)
    assert len(alerts) == 0


def test_anomaly_horizon_alignment_worst_case_and_day30():
    """Worst-case KPI and Day-30 KPI must reference the full 30-day forecast horizon without inversion."""
    mock_results = {
        "Steep Decline Segment": {
            "historical": pd.Series([70.0] * 100),
            "forecast": pd.DataFrame({
                "ds": pd.date_range("2025-01-01", periods=30),
                "yhat":       np.linspace(60.0, 10.0, 30),
                "yhat_lower": np.linspace(50.0, 2.0, 30),
                "yhat_upper": np.linspace(70.0, 18.0, 30),
            })
        }
    }
    alerts = detect_anomalies(mock_results)
    assert len(alerts) == 1
    alert = alerts[0]
    # min_lower must cover the full 30 days and never exceed day 30 point forecast on a declining series
    assert alert["min_lower"] == 2.0
    assert alert["fhs_day30"] == 10.0
    assert alert["min_lower"] <= alert["fhs_day30"]


def test_alert_action_matches_severity():
    """Alert recommended actions must correspond to alert severity (CRITICAL -> RED action, WARNING -> AMBER action)."""
    from api_server import _get_action, KNOWN_SEGMENTS

    for seg in KNOWN_SEGMENTS:
        crit_action = _get_action(seg, "RED")
        warn_action = _get_action(seg, "AMBER")
        green_action = _get_action(seg, "GREEN")

        assert crit_action != green_action, f"Critical action for {seg} must not be upsell/green"
        assert "Escalate" in crit_action or "Flag" in crit_action or "Urgent" in crit_action
        assert "Upsell" not in crit_action and "Retain" not in crit_action
        assert "Upsell" not in warn_action and "Cross-sell" not in warn_action


# ── ML Pipeline output tests ─────────────────────────────────────────────────

def test_features_csv_exists():
    """ML pipeline must produce features.csv with correct shape."""
    path = os.path.join(os.path.dirname(__file__), "..", "model_results", "features.csv")
    if not os.path.exists(path):
        pytest.skip("model_results/features.csv not found — run ml_pipeline.py first")
    df = pd.read_csv(path)
    assert len(df) == 1000, f"Expected 1000 rows, got {len(df)}"
    assert "risk_tier" in df.columns
    assert "_fhs_mean" in df.columns


def test_fhs_mean_not_in_model_features():
    """fhs_mean must NOT be in the classifier's input feature list (data leakage prevention)."""
    import json
    path = os.path.join(os.path.dirname(__file__), "..", "model_results", "classification_report.json")
    if not os.path.exists(path):
        pytest.skip("model_results/classification_report.json not found")
    with open(path) as f:
        data = json.load(f)
    feature_cols = data["feature_columns"]
    assert "fhs_mean" not in feature_cols, "fhs_mean found in feature columns — data leakage!"
    assert "_fhs_mean" not in feature_cols, "_fhs_mean found in feature columns — data leakage!"


def test_model_results_json_valid():
    """All ML pipeline JSON outputs must be parseable."""
    import json
    results_dir = os.path.join(os.path.dirname(__file__), "..", "model_results")
    if not os.path.exists(results_dir):
        pytest.skip("model_results/ not found")
    for fname in ["classification_report.json", "clustering.json",
                   "forecast_metrics.json", "statistical_tests.json"]:
        path = os.path.join(results_dir, fname)
        assert os.path.exists(path), f"{fname} missing"
        with open(path) as f:
            data = json.load(f)
        assert isinstance(data, dict), f"{fname} is not a dict"


def test_rf_accuracy_in_healthy_range():
    """Audited RF accuracy should exceed majority baseline without exceeding 0.97 leakage bound."""
    import json
    path = os.path.join(os.path.dirname(__file__), "..", "model_results", "classification_report.json")
    if not os.path.exists(path):
        pytest.skip("model_results/classification_report.json not found")
    with open(path) as f:
        data = json.load(f)
    rf_acc = data["models"]["random_forest"]["accuracy"]
    maj_acc = data["models"]["majority_class"]["accuracy"]
    assert maj_acc < rf_acc <= 0.97, f"Audited RF accuracy {rf_acc} unexpected vs majority {maj_acc}"


# ── Forecaster confidence band & seasonal model tests ────────────────────────

def test_live_forecaster_uses_seasonal_holt_winters_m30():
    """Live forecaster must fit seasonal damped Holt-Winters (m=30) on >= 60-day series."""
    from forecaster import LOOKBACK_DAYS, SEASONAL_PERIODS, forecast_segment_with_model

    assert LOOKBACK_DAYS >= 2 * SEASONAL_PERIODS
    assert SEASONAL_PERIODS == 30
    rng = np.random.default_rng(42)
    t = np.arange(LOOKBACK_DAYS)
    seasonal_signal = 70.0 + 3.0 * np.sin(2 * np.pi * t / 30.0) + rng.normal(0, 0.2, LOOKBACK_DAYS)
    series = pd.Series(seasonal_signal, index=pd.date_range("2024-01-01", periods=LOOKBACK_DAYS, freq="D"))
    fc, model_used = forecast_segment_with_model(series)
    assert model_used == "holt_winters_m30"
    assert len(fc) == 30
    assert (fc["yhat_upper"] >= fc["yhat_lower"]).all()


def test_confidence_band_grows_with_horizon():
    """Confidence interval must widen over the forecast horizon for both seasonal HW and fallback."""
    from forecaster import forecast_segment

    rng = np.random.default_rng(42)
    for n_days in (180, 45):
        series = pd.Series(
            rng.normal(70, 2, n_days),
            index=pd.date_range("2024-01-01", periods=n_days, freq="D"),
        )
        fc = forecast_segment(series)
        day1_width = fc["yhat_upper"].iloc[0] - fc["yhat_lower"].iloc[0]
        day30_width = fc["yhat_upper"].iloc[-1] - fc["yhat_lower"].iloc[-1]
        assert day30_width > day1_width, (
            f"n={n_days}: Day 30 band width ({day30_width:.2f}) should be wider than day 1 ({day1_width:.2f})"
        )


def test_residual_std_floor_is_continuous():
    """Low-variance series below sigma=0.5 must use a continuous 0.5 floor without a jump to 2.0."""
    from forecaster import forecast_segment

    dates = pd.date_range("2024-01-01", periods=180, freq="D")
    # Constant series -> raw diff std = 0.0 -> floored continuously at 0.5
    flat = pd.Series(np.full(180, 50.0), index=dates)
    fc_flat = forecast_segment(flat)
    expected_margin_d30 = 1.96 * 0.5 * np.sqrt(30)
    assert abs((fc_flat["yhat"].iloc[-1] - fc_flat["yhat_lower"].iloc[-1]) - expected_margin_d30) <= 0.02

    # Alternating +/-0.24 -> diff std ~0.48 (just below 0.5) vs +/-0.26 -> diff std ~0.52 (just above 0.5)
    t = np.arange(180)
    below = pd.Series(60.0 + 0.24 * ((-1.0) ** t), index=dates)
    above = pd.Series(60.0 + 0.26 * ((-1.0) ** t), index=dates)
    w_below = forecast_segment(below)["yhat_upper"].iloc[-1] - forecast_segment(below)["yhat_lower"].iloc[-1]
    w_above = forecast_segment(above)["yhat_upper"].iloc[-1] - forecast_segment(above)["yhat_lower"].iloc[-1]
    assert w_below <= w_above + 0.05, f"Discontinuity detected across sigma=0.5: below={w_below:.2f}, above={w_above:.2f}"
    assert abs(w_above - w_below) < 1.5, f"Unexpected jump across sigma=0.5: below={w_below:.2f}, above={w_above:.2f}"


# ── API endpoint tests ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def api_client():
    """Flask test client for API smoke tests."""
    from api_server import app
    app.config["TESTING"] = True
    return app.test_client()


def test_api_segments(api_client):
    """GET /api/segments must return 8 segments."""
    resp = api_client.get("/api/segments")
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data) == 8


def test_api_model_metrics(api_client):
    """GET /api/model-metrics must return data or null for each section."""
    resp = api_client.get("/api/model-metrics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "classification_report" in data
    assert "forecast_metrics" in data
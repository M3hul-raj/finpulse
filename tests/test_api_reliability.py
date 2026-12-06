"""
test_api_reliability.py
Tests for Flask API health endpoints, cold-start precomputed cache behavior,
input validation (shock bounds, segment validation), and mocked alert responses.
"""

import os
import sys
import threading
import time
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import api_server


@pytest.fixture
def client():
    api_server.app.config["TESTING"] = True
    return api_server.app.test_client()


def test_health_endpoints_instant_and_label_synthetic(client):
    for route in ("/health", "/api/health"):
        resp = client.get(route)
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["status"] == "ok"
        assert body["synthetic_data"] is True


def test_shock_param_validation_rejects_invalid_inputs(client):
    for bad in ("abc", "12.5", "-1", "-50", "101", "999"):
        for endpoint in ("/api/portfolio", "/api/heatmap", "/api/forecast", "/api/alerts"):
            resp = client.get(f"{endpoint}?shock={bad}")
            assert resp.status_code == 400, f"{endpoint}?shock={bad} returned {resp.status_code}"
            assert "error" in resp.get_json()


def test_forecast_rejects_unknown_segment_with_404(client):
    resp = client.get("/api/forecast?segment=NonExistentSegment&shock=0")
    assert resp.status_code == 404
    assert "not found" in resp.get_json()["error"].lower()


def test_baseline_endpoints_serve_precomputed_cache_without_loading_csv(client):
    # Remove raw_data if loaded elsewhere and verify baseline_cache.json serves shock=0 directly
    api_server._cache.pop("raw_data", None)
    api_server._cache.pop("heatmap_0", None)
    api_server._cache.pop("forecasts_0", None)

    resp_p = client.get("/api/portfolio?shock=0")
    resp_h = client.get("/api/heatmap?shock=0")
    resp_f = client.get("/api/forecast?segment=Daily%20Wage&shock=0")

    assert (api_server.MODEL_DIR / "baseline_cache.json").exists()
    assert resp_p.status_code == 200
    assert resp_p.get_json()["synthetic"] is True
    assert resp_h.status_code == 200
    assert len(resp_h.get_json()) == 8
    assert resp_f.status_code == 200
    assert resp_f.get_json()["synthetic"] is True
    # CSV was NOT touched for baseline shock=0 requests
    assert "raw_data" not in api_server._cache


def test_alerts_endpoint_baseline_has_no_cliff_alerts(client):
    api_server._cache.pop("alerts_payload_0", None)
    resp = client.get("/api/alerts?shock=0")
    assert resp.status_code == 200
    assert resp.get_json() == []


def test_alerts_endpoint_caches_and_returns_mocked_explanations(client):
    api_server._cache.pop("alerts_payload_0", None)
    sample_alerts = [{
        "segment": "Daily Wage",
        "min_lower": 28.0,
        "fhs_day1": 48.7,
        "fhs_day30": 49.0,
        "declining": False,
        "severity": "CRITICAL",
    }]
    mock_meta = {
        "Daily Wage": {
            "explanation": "Mocked intervention plan.",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "fallback_used": False,
            "attempts": [{"provider": "gemini", "model": "gemini-3.5-flash-lite", "status": "ok"}],
        }
    }
    with patch("api_server.detect_anomalies", return_value=sample_alerts), \
         patch("api_server.explain_all_alerts_with_meta", return_value=mock_meta) as mock_exp:
        resp1 = client.get("/api/alerts?shock=0")
        resp2 = client.get("/api/alerts?shock=0")

    api_server._cache.pop("alerts_payload_0", None)
    assert resp1.status_code == 200
    data1 = resp1.get_json()
    data2 = resp2.get_json()
    assert data1 == data2
    assert len(data1) == 1
    assert data1[0]["explanation"] == "Mocked intervention plan."
    assert data1[0]["provider"] == "gemini"
    assert data1[0]["model"] == "gemini-3.5-flash-lite"
    assert data1[0]["fallback_used"] is False
    # Second call served from cache without calling LLM again
    assert mock_exp.call_count == 1


def test_alerts_endpoint_marks_offline_fallback_metadata(client, monkeypatch):
    api_server._cache.pop("alerts_payload_0", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    sample_alerts = [{
        "segment": "Daily Wage",
        "min_lower": 28.0,
        "fhs_day1": 48.7,
        "fhs_day30": 49.0,
        "declining": False,
        "severity": "CRITICAL",
    }]
    with patch("api_server.detect_anomalies", return_value=sample_alerts):
        resp = client.get("/api/alerts?shock=0")

    api_server._cache.pop("alerts_payload_0", None)
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data) == 1
    assert data[0]["provider"] == "curated_fallback"
    assert data[0]["model"] == "deterministic"
    assert data[0]["fallback_used"] is True


def test_unknown_api_route_returns_json_404(client):
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404
    assert resp.is_json
    assert "error" in resp.get_json()


def test_missing_csv_returns_503_for_shock_without_scheduling(client, monkeypatch, tmp_path):
    api_server._cache.pop("raw_data", None)
    api_server._cache.pop("heatmap_33", None)
    monkeypatch.setattr(api_server, "DATA_DIR", tmp_path / "missing_data")

    with patch.object(api_server._executor, "submit") as mock_submit:
        resp = client.get("/api/heatmap?shock=33")

    assert resp.status_code == 503
    assert resp.is_json
    assert "error" in resp.get_json()
    mock_submit.assert_not_called()


def test_shock_compute_is_single_flight(client, monkeypatch):
    api_server._ensure_baseline_cached("heatmap_0")
    baseline_df = api_server._cache["heatmap_0"]
    api_server._cache.pop("heatmap_42", None)
    api_server._shock_cache_order["heatmap"].pop(42, None)
    # Mark raw_data present so the test works on fresh clones without data/historical.csv
    had_raw = "raw_data" in api_server._cache
    if not had_raw:
        api_server._cache["raw_data"] = object()

    started = threading.Event()
    release = threading.Event()
    calls = 0

    def fake_get_heatmap(shock_pct):
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=5.0)
        api_server._store_cache("heatmap", shock_pct, baseline_df)
        return baseline_df

    monkeypatch.setattr(api_server, "_get_heatmap", fake_get_heatmap)
    try:
        statuses = [client.get("/api/heatmap?shock=42").status_code for _ in range(5)]
        assert statuses == [202, 202, 202, 202, 202]
        assert started.wait(timeout=2.0)
        release.set()

        deadline = time.monotonic() + 5.0
        final_status = None
        while time.monotonic() < deadline:
            r = client.get("/api/heatmap?shock=42")
            final_status = r.status_code
            if final_status == 200:
                break
            time.sleep(0.02)

        assert final_status == 200
        assert calls == 1
        assert "heatmap_42" not in api_server._in_flight
    finally:
        release.set()
        api_server._cache.pop("heatmap_42", None)
        api_server._shock_cache_order["heatmap"].pop(42, None)
        if not had_raw:
            api_server._cache.pop("raw_data", None)


def test_shock_cache_is_bounded_and_pins_baseline():
    api_server._ensure_baseline_cached("heatmap_0")
    limit = api_server.MAX_SHOCK_CACHE_ENTRIES
    test_shocks = list(range(60, 60 + limit + 3))
    try:
        for s in test_shocks:
            api_server._store_cache("heatmap", s, f"payload_{s}")

        cached_non_baseline = [s for s in test_shocks if f"heatmap_{s}" in api_server._cache]
        assert len(cached_non_baseline) == limit
        assert cached_non_baseline == test_shocks[-limit:]
        assert "heatmap_0" in api_server._cache
    finally:
        for s in test_shocks:
            api_server._cache.pop(f"heatmap_{s}", None)
            api_server._shock_cache_order["heatmap"].pop(s, None)

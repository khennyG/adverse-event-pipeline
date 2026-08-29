"""API integration tests against a synthetic results directory."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    """App wired to a small synthetic results/flat dataset."""
    rng = np.random.default_rng(1)
    n = 40
    a = rng.integers(3, 80, n)
    b = rng.integers(50, 500, n)
    c = rng.integers(50, 500, n)
    d = rng.integers(5000, 50000, n)
    signals = pd.DataFrame({
        "drug": [f"DRUG{i % 8}" for i in range(n)],
        "event": [f"EVENT{i}" for i in range(n)],
        "soc_name": ["Cardiac disorders" if i % 2 else None for i in range(n)],
        "a": a, "b": b, "c": c, "d": d,
        "n_reports": a,
        "expected": (a + b) * (a + c) / (a + b + c + d),
        "prr": rng.uniform(0.5, 30, n), "prr_lower": rng.uniform(0.4, 5, n),
        "prr_upper": rng.uniform(30, 60, n), "chi2": rng.uniform(0, 50, n),
        "p_value": rng.uniform(0, 1, n), "p_adjusted": rng.uniform(0, 1, n),
        "ror": rng.uniform(0.5, 30, n), "ror_lower": rng.uniform(0.4, 5, n),
        "ror_upper": rng.uniform(30, 60, n),
        "ic": rng.uniform(-2, 5, n), "ic025": rng.uniform(-3, 4, n),
        "ic975": rng.uniform(4, 6, n),
        "ebgm": rng.uniform(0.5, 20, n), "eb05": rng.uniform(0.3, 10, n),
        "eb95": rng.uniform(10, 30, n),
    })
    signals["signal_prr"] = signals["prr"] >= 2
    signals["signal_ror"] = signals["ror_lower"] > 1
    signals["signal_ic"] = signals["ic025"] > 0
    signals["signal_ebgm"] = signals["eb05"] >= 1
    signals["n_methods_signal"] = signals[
        ["signal_prr", "signal_ror", "signal_ic", "signal_ebgm"]
    ].sum(axis=1)
    signals["fdr_significant"] = signals["p_adjusted"] < 0.05

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    signals.to_parquet(results_dir / "signals.parquet", index=False)
    (results_dir / "summary.json").write_text(json.dumps({
        "quarters": ["2024Q1"], "cases": 1000, "ingredients": 8,
        "preferred_terms": 40, "pairs_scored": n,
        "signals_prr": int(signals["signal_prr"].sum()),
        "signals_ror": int(signals["signal_ror"].sum()),
        "signals_ic": int(signals["signal_ic"].sum()),
        "signals_ebgm": int(signals["signal_ebgm"].sum()),
        "signals_all_methods": int((signals["n_methods_signal"] == 4).sum()),
        "fdr_significant": int(signals["fdr_significant"].sum()),
    }))

    flat_dir = tmp_path / "processed" / "flat"
    flat_dir.mkdir(parents=True)
    pd.DataFrame({
        "caseid": ["1", "2"],
        "primaryid": ["10", "20"],
        "quarter": ["2024Q1", "2024Q1"],
        "ingredient": ["DRUG0", "DRUG0"],
        "match_source": ["prod_ai", "prod_ai"],
        "pt": ["EVENT0", "EVENT8"],
        "soc_name": [None, None],
        "age_years": [65.0, None],
        "sex": ["F", "M"],
        "reporter_country": ["US", "GB"],
        "event_dt": ["20240101", None],
        "serious_outcome": ["HO", None],
    }).to_parquet(flat_dir / "2024Q1.parquet", index=False)

    from src.api.data import store
    from src.api.main import app

    monkeypatch.setattr(store, "results_dir", results_dir)
    monkeypatch.setattr(store, "processed_dir", tmp_path / "processed")
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["results_loaded"] is True
        assert body["pairs_available"] == 40


class TestStats:
    def test_stats(self, client):
        resp = client.get("/api/v1/stats")
        assert resp.status_code == 200
        assert resp.json()["pairs_scored"] == 40


class TestSignals:
    def test_list_default(self, client):
        resp = client.get("/api/v1/signals")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] >= 1
        first = body["signals"][0]
        assert {"drug", "event", "ebgm", "contingency"} <= set(first)

    def test_drug_filter(self, client):
        resp = client.get("/api/v1/signals", params={"drug": "DRUG0", "signals_only": False})
        assert all(s["drug"] == "DRUG0" for s in resp.json()["signals"])

    def test_pagination(self, client):
        resp = client.get(
            "/api/v1/signals", params={"signals_only": False, "page_size": 5, "page": 2}
        )
        body = resp.json()
        assert len(body["signals"]) == 5
        assert body["page"] == 2

    def test_detail_found(self, client):
        resp = client.get("/api/v1/signals/DRUG0/EVENT0")
        assert resp.status_code == 200
        assert resp.json()["drug"] == "DRUG0"

    def test_detail_missing(self, client):
        assert client.get("/api/v1/signals/NOPE/NADA").status_code == 404


class TestDrugProfile:
    def test_profile(self, client):
        resp = client.get("/api/v1/drugs/DRUG0/profile")
        assert resp.status_code == 200
        body = resp.json()
        assert body["pairs_scored"] == 5
        assert isinstance(body["soc_breakdown"], dict)

    def test_missing_drug(self, client):
        assert client.get("/api/v1/drugs/NOPE/profile").status_code == 404


class TestCases:
    def test_case_drilldown(self, client):
        resp = client.get("/api/v1/cases/DRUG0/EVENT0")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_returned"] == 1
        case = body["cases"][0]
        assert case["caseid"] == "1"
        assert case["age_years"] == 65.0
        assert "EVENT0" in case["all_reactions"]

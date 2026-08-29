"""Tests for case-level deduplication.

Includes the regression test for the demographics-only fingerprint bug:
two different patients who happen to share sex, age decade, event month,
and country must NOT be merged unless their drugs and reactions match too.
"""

import pandas as pd
import pytest

from src.transform.deduplicator import (
    deduplicate_by_version,
    deduplicate_probabilistic,
    run_deduplication,
)


@pytest.fixture
def demo_with_versions():
    return pd.DataFrame({
        "primaryid": ["1001", "1002", "2001", "3001", "3002", "3003"],
        "caseid": ["100", "100", "200", "300", "300", "300"],
        "caseversion": ["1", "2", "1", "1", "2", "3"],
        "sex": ["F", "F", "M", "F", "F", "F"],
    })


class TestVersionDedup:
    def test_keeps_latest_version(self, demo_with_versions):
        result = deduplicate_by_version(demo_with_versions)
        assert len(result) == 3
        kept = set(result["primaryid"])
        assert kept == {"1002", "2001", "3003"}

    def test_legacy_no_caseversion_uses_primaryid(self):
        # Legacy AERS: multiple ISRs per case, no caseversion column
        demo = pd.DataFrame({
            "primaryid": ["500", "600", "700"],
            "caseid": ["50", "50", "51"],
        })
        result = deduplicate_by_version(demo)
        assert set(result["primaryid"]) == {"600", "700"}

    def test_no_caseid_passthrough(self):
        demo = pd.DataFrame({"primaryid": ["1", "2"]})
        assert len(deduplicate_by_version(demo)) == 2


class TestProbabilisticDedup:
    def _demo(self):
        # Two reports, same demographics: 60s female, US, event 2024-03
        return pd.DataFrame({
            "primaryid": ["1", "2"],
            "caseid": ["10", "20"],
            "sex": ["F", "F"],
            "age": ["65", "67"],
            "age_cod": ["YR", "YR"],
            "event_dt": ["20240315", "20240320"],
            "reporter_country": ["US", "US"],
            "fda_dt": ["20240401", "20240402"],
        })

    def test_same_demographics_different_content_not_merged(self):
        """Regression: demographics alone must never merge two cases."""
        demo = self._demo()
        drug = pd.DataFrame({
            "primaryid": ["1", "2"],
            "drugname": ["WARFARIN", "METFORMIN"],
            "role_cod": ["PS", "PS"],
        })
        reac = pd.DataFrame({
            "primaryid": ["1", "2"],
            "pt": ["Gastrointestinal haemorrhage", "Lactic acidosis"],
        })
        result = deduplicate_probabilistic(demo, drug=drug, reac=reac)
        assert len(result) == 2

    def test_same_demographics_same_content_merged(self):
        demo = self._demo()
        drug = pd.DataFrame({
            "primaryid": ["1", "2"],
            "drugname": ["WARFARIN", "warfarin"],  # case-insensitive
            "role_cod": ["PS", "PS"],
        })
        reac = pd.DataFrame({
            "primaryid": ["1", "2"],
            "pt": ["Gastrointestinal haemorrhage", "GASTROINTESTINAL HAEMORRHAGE"],
        })
        # Same age decade (65 and 67 are both 60s) and same event month
        demo["event_dt"] = ["20240315", "20240315"]
        result = deduplicate_probabilistic(demo, drug=drug, reac=reac)
        assert len(result) == 1
        # Earliest FDA receipt survives
        assert result.iloc[0]["primaryid"] == "1"

    def test_empty_content_never_merged(self):
        """Reports with no drug/reaction rows are missing data, not duplicates."""
        demo = self._demo()
        demo["event_dt"] = ["20240315", "20240315"]
        drug = pd.DataFrame({"primaryid": [], "drugname": [], "role_cod": []})
        reac = pd.DataFrame({"primaryid": [], "pt": []})
        result = deduplicate_probabilistic(demo, drug=drug, reac=reac)
        assert len(result) == 2

    def test_concomitant_drugs_ignored_in_fingerprint(self):
        """Only suspect drugs matter: different concomitants, same suspects."""
        demo = self._demo()
        demo["event_dt"] = ["20240315", "20240315"]
        demo["age"] = ["65", "65"]
        drug = pd.DataFrame({
            "primaryid": ["1", "1", "2", "2"],
            "drugname": ["WARFARIN", "ATORVASTATIN", "WARFARIN", "LISINOPRIL"],
            "role_cod": ["PS", "C", "PS", "C"],
        })
        reac = pd.DataFrame({
            "primaryid": ["1", "2"],
            "pt": ["Gastrointestinal haemorrhage", "Gastrointestinal haemorrhage"],
        })
        result = deduplicate_probabilistic(demo, drug=drug, reac=reac)
        assert len(result) == 1


class TestFullPipeline:
    def test_run_deduplication(self, demo_with_versions):
        result = run_deduplication(demo_with_versions, probabilistic=False)
        assert len(result) == 3

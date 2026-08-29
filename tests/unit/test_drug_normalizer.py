"""Tests for drug name normalization (offline: no RxNorm API calls)."""

import pandas as pd
import pytest

from src.transform.drug_normalizer import (
    DrugNormalizer,
    RxNormMatch,
    clean_drug_name,
    split_combination,
)


class TestCleanDrugName:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("ASPIRIN 500MG TABLET", "ASPIRIN"),
            ("  lipitor 10 mg  ", "LIPITOR"),
            ("METFORMIN HCL EXTENDED RELEASE", "METFORMIN HCL"),
            ("HUMIRA (ADALIMUMAB)", "HUMIRA"),
            ("IBUPROFEN (UNKNOWN STRENGTH)", "IBUPROFEN"),
            ("PREDNISONE ORAL SOLUTION 5 MG/ML", "PREDNISONE"),
            ("", ""),
        ],
    )
    def test_cleaning(self, raw, expected):
        assert clean_drug_name(raw) == expected

    def test_non_string(self):
        assert clean_drug_name(None) == ""


class TestSplitCombination:
    def test_faers_backslash(self):
        assert split_combination("FLUTICASONE PROPIONATE\\SALMETEROL XINAFOATE") == (
            "FLUTICASONE PROPIONATE",
            "SALMETEROL XINAFOATE",
        )

    def test_semicolon(self):
        assert split_combination("AMLODIPINE; BENAZEPRIL") == ("AMLODIPINE", "BENAZEPRIL")

    def test_single_ingredient_untouched(self):
        assert split_combination("METFORMIN") == ("METFORMIN",)

    def test_duplicates_collapse(self):
        assert split_combination("ASPIRIN\\ASPIRIN") == ("ASPIRIN",)


class TestNormalizeFrame:
    @pytest.fixture
    def normalizer(self, monkeypatch):
        n = DrugNormalizer(cache_path=None)
        # Never touch the network in unit tests
        monkeypatch.setattr(
            n,
            "_resolve_via_api",
            lambda name: RxNormMatch("999", "RESOLVED " + name, ("RESOLVED " + name,), 100.0, "exact"),
        )
        return n

    def test_prod_ai_wins(self, normalizer):
        drug = pd.DataFrame({
            "primaryid": ["1", "2"],
            "drugname": ["ADVAIR DISKUS", "TYLENOL"],
            "prod_ai": ["FLUTICASONE PROPIONATE\\SALMETEROL XINAFOATE", "ACETAMINOPHEN"],
        })
        normalized, coverage = normalizer.normalize_frame(drug, api_budget=0)
        # Combination exploded into two ingredient rows
        advair = normalized[normalized["primaryid"] == "1"]
        assert set(advair["ingredient"]) == {"FLUTICASONE PROPIONATE", "SALMETEROL XINAFOATE"}
        assert (normalized["match_source"] == "prod_ai").all()
        prod_ai_row = coverage[coverage["source"] == "prod_ai"].iloc[0]
        assert prod_ai_row["mention_share"] == 1.0

    def test_api_used_when_no_prod_ai(self, normalizer):
        drug = pd.DataFrame({
            "primaryid": ["1"],
            "drugname": ["OZEMPIC"],
            "prod_ai": [None],
        })
        normalized, _ = normalizer.normalize_frame(drug, api_budget=10)
        assert normalized.iloc[0]["ingredient"] == "RESOLVED OZEMPIC"
        assert normalized.iloc[0]["match_source"] == "exact"

    def test_budget_zero_leaves_names_unresolved(self, monkeypatch):
        n = DrugNormalizer(cache_path=None)
        monkeypatch.setattr(
            n, "_resolve_via_api",
            lambda name: pytest.fail("API must not be called with budget 0"),
        )
        drug = pd.DataFrame({
            "primaryid": ["1"],
            "drugname": ["SOMEDRUG"],
            "prod_ai": [None],
        })
        normalized, coverage = n.normalize_frame(drug, api_budget=0)
        assert normalized.iloc[0]["ingredient"] == "SOMEDRUG"
        assert normalized.iloc[0]["match_source"] == "none"

    def test_frequency_ordering_spends_budget_on_common_names(self, monkeypatch):
        n = DrugNormalizer(cache_path=None)
        calls = []

        def fake_resolve(name):
            calls.append(name)
            return RxNormMatch("1", name, (name,), 100.0, "exact")

        monkeypatch.setattr(n, "_resolve_via_api", fake_resolve)
        drug = pd.DataFrame({
            "primaryid": [str(i) for i in range(5)],
            "drugname": ["COMMON", "COMMON", "COMMON", "COMMON", "RARE"],
            "prod_ai": [None] * 5,
        })
        n.normalize_frame(drug, api_budget=1)
        assert calls == ["COMMON"]


class TestCache:
    def test_cache_roundtrip(self, tmp_path, monkeypatch):
        cache_file = tmp_path / "cache.json"
        n1 = DrugNormalizer(cache_path=cache_file)
        monkeypatch.setattr(
            n1, "_resolve_via_api",
            lambda name: RxNormMatch("42", "ASPIRIN", ("ASPIRIN",), 100.0, "exact"),
        )
        n1.normalize("aspirin 81mg")
        n1.save_cache()
        assert cache_file.exists()

        n2 = DrugNormalizer(cache_path=cache_file)
        monkeypatch.setattr(
            n2, "_resolve_via_api",
            lambda name: pytest.fail("cached name must not hit the API"),
        )
        match = n2.normalize("aspirin 81mg")
        assert match.source == "cache"
        assert match.ingredients == ("ASPIRIN",)


class TestSaltStripping:
    """WARFARIN SODIUM and WARFARIN must be one identity; ester forms
    that distinguish real actives must not merge."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("WARFARIN SODIUM", "WARFARIN"),
            ("METFORMIN HYDROCHLORIDE", "METFORMIN"),
            ("AMLODIPINE BESYLATE", "AMLODIPINE"),
            ("NAPROXEN SODIUM MONOHYDRATE", "NAPROXEN"),
            ("FLUTICASONE PROPIONATE", "FLUTICASONE PROPIONATE"),  # ester: distinct active
            ("FLUTICASONE FUROATE", "FLUTICASONE FUROATE"),
            ("CALCIUM", "CALCIUM"),  # a bare salt is its own identity
            ("WARFARIN", "WARFARIN"),
        ],
    )
    def test_strip(self, raw, expected):
        from src.transform.drug_normalizer import strip_salt_form

        assert strip_salt_form(raw) == expected

    def test_combination_stripped(self):
        assert split_combination("AMLODIPINE BESYLATE\\BENAZEPRIL HYDROCHLORIDE") == (
            "AMLODIPINE",
            "BENAZEPRIL",
        )

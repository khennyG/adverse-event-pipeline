"""Tests for stratified analysis and the Mantel-Haenszel estimator."""

import numpy as np
import pandas as pd
import pytest

from src.signal_detection.stratification import (
    assign_strata,
    mantel_haenszel_ror,
    stratum_tables,
)


class TestMantelHaenszel:
    def test_hand_computed_reference(self):
        # Two strata, hand-computed:
        #   S1: a=10 b=20 c=5  d=40, n=75, R=10*40/75=5.3333, S=20*5/75=1.3333
        #   S2: a=4  b=16 c=8  d=32, n=60, R=4*32/60=2.1333,  S=16*8/60=2.1333
        # OR_MH = (5.3333+2.1333)/(1.3333+2.1333) = 7.4667/3.4667 = 2.1538
        tables = pd.DataFrame({
            "stratum": ["S1", "S2"],
            "a": [10, 4], "b": [20, 16], "c": [5, 8], "d": [40, 32],
        })
        result = mantel_haenszel_ror(tables)
        assert result["or_mh"] == pytest.approx(2.1538, abs=1e-3)
        assert result["lower"] < result["or_mh"] < result["upper"]
        assert result["strata_used"] == 2

    def test_single_stratum_equals_crude_or(self):
        tables = pd.DataFrame({"stratum": ["all"], "a": [30], "b": [70], "c": [50], "d": [850]})
        result = mantel_haenszel_ror(tables)
        crude = (30 * 850) / (70 * 50)
        assert result["or_mh"] == pytest.approx(crude, rel=1e-9)

    def test_empty_margins_return_nan(self):
        tables = pd.DataFrame({"stratum": ["S1"], "a": [0], "b": [10], "c": [0], "d": [90]})
        result = mantel_haenszel_ror(tables)
        assert np.isnan(result["or_mh"])

    def test_confounding_scenario(self):
        # Classic confounding: within each stratum OR = 1, but pooling the
        # strata crudely produces OR > 1. MH must recover the null.
        tables = pd.DataFrame({
            "stratum": ["young", "old"],
            "a": [1, 40], "b": [99, 60], "c": [10, 40], "d": [990, 60],
        })
        result = mantel_haenszel_ror(tables)
        # Per-stratum ORs: (1*990)/(99*10)=1.0 and (40*60)/(60*40)=1.0
        assert result["or_mh"] == pytest.approx(1.0, abs=1e-9)
        # The crude OR on the collapsed table is confounded upward
        a, b, c, d = 41, 159, 50, 1050
        crude = (a * d) / (b * c)
        assert crude > 2.0


class TestStrataAssignment:
    @pytest.fixture
    def flat(self):
        return pd.DataFrame({
            "caseid": ["1", "2", "3", "4"],
            "ingredient": ["A", "A", "B", "B"],
            "pt": ["X", "Y", "X", "Y"],
            "age_years": [30.0, 70.0, np.nan, 10.0],
            "sex": ["F", "M", None, "F"],
        })

    def test_age_bands(self, flat):
        strata = assign_strata(flat, by="age")
        assert list(strata) == ["18-44", "65-74", "age-unknown", "0-17"]

    def test_age_sex_combined(self, flat):
        strata = assign_strata(flat, by="age_sex")
        assert strata.iloc[0] == "18-44/F"
        assert strata.iloc[2] == "age-unknown/U"

    def test_invalid_raises(self, flat):
        with pytest.raises(ValueError):
            assign_strata(flat, by="country")


class TestStratumTables:
    def test_cells_sum_to_case_count(self):
        flat = pd.DataFrame({
            "caseid": ["1", "2", "3", "4", "5"],
            "ingredient": ["A", "A", "B", "B", "A"],
            "pt": ["X", "Y", "X", "Y", "X"],
            "age_years": [30.0, 35.0, 70.0, 72.0, 33.0],
            "sex": ["F", "F", "M", "M", "F"],
        })
        strata = assign_strata(flat, by="sex")
        tables = stratum_tables(flat, "A", "X", strata)
        assert tables[["a", "b", "c", "d"]].to_numpy().sum() == 5
        f_row = tables[tables["stratum"] == "F"].iloc[0]
        assert f_row["a"] == 2  # cases 1 and 5
        assert f_row["b"] == 1  # case 2

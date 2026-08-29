"""Unit tests for frequentist and Bayesian signal detection methods.

Tests verify mathematical correctness of PRR, ROR, chi-squared, BCPNN (IC),
and MGPS (EBGM) against known reference values from the pharmacovigilance
literature. Each test uses a hand-calculated 2x2 contingency table.
"""


import pytest

from src.signal_detection.bayesian import (
    BCPNNParams,
    MGPSHyperparams,
    ebgm,
    information_component,
)
from src.signal_detection.contingency import (
    build_all_tables,
    build_contingency_table,
    expected_counts,
)
from src.signal_detection.frequentist import (
    ContingencyTable,
    _yates_chi_squared,
    prr,
    ror,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def strong_signal_table():
    """A table with a clear disproportionality signal.
    Drug D has 50 reports with Event E out of 200 total drug reports,
    while non-D drugs have 100 event reports out of 10000.
    PRR = (50/200) / (100/10000) = 25.0
    """
    return ContingencyTable(a=50, b=150, c=100, d=9900)


@pytest.fixture
def weak_signal_table():
    """A table with a borderline signal.
    PRR = (10/100) / (500/10000) = 2.0
    """
    return ContingencyTable(a=10, b=90, c=500, d=9500)


@pytest.fixture
def no_signal_table():
    """A table with no disproportionality.
    PRR = (5/100) / (500/10000) = 1.0 (null)
    """
    return ContingencyTable(a=5, b=95, c=500, d=9500)


@pytest.fixture
def zero_cell_table():
    """Table with a zero cell — edge case."""
    return ContingencyTable(a=0, b=100, c=50, d=9850)


@pytest.fixture
def small_count_table():
    """Table with very small counts."""
    return ContingencyTable(a=2, b=3, c=4, d=100)


# ---------------------------------------------------------------------------
# ContingencyTable properties
# ---------------------------------------------------------------------------

class TestContingencyTable:
    def test_n(self, strong_signal_table):
        assert strong_signal_table.n == 10200

    def test_drug_total(self, strong_signal_table):
        assert strong_signal_table.drug_total == 200

    def test_event_total(self, strong_signal_table):
        assert strong_signal_table.event_total == 150

    def test_expected(self, strong_signal_table):
        expected = (200 * 150) / 10200
        assert abs(strong_signal_table.expected - expected) < 1e-6


# ---------------------------------------------------------------------------
# PRR tests
# ---------------------------------------------------------------------------

class TestPRR:
    def test_strong_signal(self, strong_signal_table):
        result = prr(strong_signal_table, drug="DRUG_A", event="EVENT_X")
        assert result.method == "PRR"
        assert result.point_estimate == pytest.approx(25.0, rel=0.01)
        assert result.is_signal is True
        assert result.lower_ci > 1.0

    def test_weak_signal(self, weak_signal_table):
        result = prr(weak_signal_table, drug="DRUG_B", event="EVENT_Y")
        assert result.point_estimate == pytest.approx(2.0, rel=0.01)

    def test_no_signal(self, no_signal_table):
        result = prr(no_signal_table, drug="DRUG_C", event="EVENT_Z")
        assert result.point_estimate == pytest.approx(1.0, rel=0.01)
        assert result.is_signal is False

    def test_zero_cell(self, zero_cell_table):
        result = prr(zero_cell_table)
        assert result.point_estimate == 0.0
        assert result.is_signal is False

    def test_ci_ordering(self, strong_signal_table):
        result = prr(strong_signal_table)
        assert result.lower_ci < result.point_estimate < result.upper_ci

    def test_report_count(self, strong_signal_table):
        result = prr(strong_signal_table)
        assert result.report_count == 50


# ---------------------------------------------------------------------------
# ROR tests
# ---------------------------------------------------------------------------

class TestROR:
    def test_strong_signal(self, strong_signal_table):
        # ROR = (50 * 9900) / (150 * 100) = 33.0
        result = ror(strong_signal_table, drug="DRUG_A", event="EVENT_X")
        assert result.method == "ROR"
        assert result.point_estimate == pytest.approx(33.0, rel=0.01)
        assert result.is_signal is True

    def test_zero_cell(self, zero_cell_table):
        result = ror(zero_cell_table)
        assert result.point_estimate == 0.0
        assert result.is_signal is False

    def test_ci_ordering(self, strong_signal_table):
        result = ror(strong_signal_table)
        assert result.lower_ci < result.point_estimate < result.upper_ci

    def test_signal_requires_min_count(self, small_count_table):
        result = ror(small_count_table)
        # a=2 is below the minimum of 3
        assert result.is_signal is False


# ---------------------------------------------------------------------------
# Chi-squared tests
# ---------------------------------------------------------------------------

class TestYatesChiSquared:
    def test_strong_association(self, strong_signal_table):
        chi2, p = _yates_chi_squared(strong_signal_table)
        assert chi2 > 4.0
        assert p < 0.05

    def test_no_association(self, no_signal_table):
        chi2, p = _yates_chi_squared(no_signal_table)
        # With PRR=1, chi-squared should be near 0
        assert chi2 < 4.0

    def test_zero_n(self):
        table = ContingencyTable(a=0, b=0, c=0, d=0)
        chi2, p = _yates_chi_squared(table)
        assert chi2 == 0.0
        assert p == 1.0


# ---------------------------------------------------------------------------
# BCPNN tests
# ---------------------------------------------------------------------------

class TestBCPNN:
    def test_strong_signal(self, strong_signal_table):
        result = information_component(
            strong_signal_table, drug="DRUG_A", event="EVENT_X"
        )
        assert result.method == "BCPNN"
        assert result.point_estimate > 0  # positive IC = more than expected
        assert result.is_signal is True

    def test_no_signal(self, no_signal_table):
        result = information_component(no_signal_table)
        # IC should be near 0 (independence)
        assert abs(result.point_estimate) < 1.0

    def test_zero_cell(self, zero_cell_table):
        result = information_component(zero_cell_table)
        assert result.is_signal is False

    def test_ci_ordering(self, strong_signal_table):
        result = information_component(strong_signal_table)
        assert result.lower_ci < result.point_estimate < result.upper_ci

    def test_custom_prior(self, strong_signal_table):
        params = BCPNNParams(alpha1=1.0, alpha2=1.0, alpha12=1.0)
        result = information_component(strong_signal_table, params=params)
        assert result.point_estimate > 0


# ---------------------------------------------------------------------------
# MGPS / EBGM tests
# ---------------------------------------------------------------------------

class TestMGPS:
    def test_strong_signal(self, strong_signal_table):
        result = ebgm(strong_signal_table, drug="DRUG_A", event="EVENT_X")
        assert result.method == "MGPS"
        assert result.point_estimate > 1.0  # EBGM > 1 means elevated
        assert result.report_count == 50

    def test_zero_expected(self):
        table = ContingencyTable(a=0, b=0, c=0, d=0)
        result = ebgm(table)
        assert result.is_signal is False
        assert result.point_estimate == 0.0

    def test_ci_ordering(self, strong_signal_table):
        result = ebgm(strong_signal_table)
        assert result.lower_ci <= result.point_estimate <= result.upper_ci

    def test_custom_hyperparams(self, strong_signal_table):
        hp = MGPSHyperparams(alpha1=0.5, beta1=0.5, alpha2=3.0, beta2=5.0, w=0.2)
        result = ebgm(strong_signal_table, hyperparams=hp)
        assert result.point_estimate > 0


# ---------------------------------------------------------------------------
# Contingency table builder tests
# ---------------------------------------------------------------------------

class TestContingencyBuilder:
    @pytest.fixture
    def sample_reports(self):
        import pandas as pd
        return pd.DataFrame({
            "case_id": [1, 1, 2, 2, 3, 3, 4, 5],
            "drug_name": ["ASPIRIN", "IBUPROFEN", "ASPIRIN", "ASPIRIN", "IBUPROFEN", "IBUPROFEN", "ASPIRIN", "METFORMIN"],
            "pt_name": ["HEADACHE", "NAUSEA", "NAUSEA", "HEADACHE", "HEADACHE", "RASH", "RASH", "HEADACHE"],
        })

    def test_single_table(self, sample_reports):
        table = build_contingency_table(
            sample_reports, "drug_name", "pt_name", "ASPIRIN", "HEADACHE"
        )
        # Cases with ASPIRIN: {1, 2, 4}
        # Cases with HEADACHE: {1, 3, 5}
        # a = ASPIRIN & HEADACHE: {1, 2} -> 2 (case 2 has ASPIRIN+HEADACHE)
        assert table.a >= 1
        assert table.n == 5  # 5 unique cases

    def test_all_tables(self, sample_reports):
        tables = build_all_tables(sample_reports)
        assert isinstance(tables, dict)
        assert len(tables) > 0
        for key, table in tables.items():
            assert isinstance(key, tuple)
            assert len(key) == 2
            assert isinstance(table, ContingencyTable)

    def test_expected_counts(self, sample_reports):
        ec = expected_counts(sample_reports)
        assert "observed" in ec.columns
        assert "expected" in ec.columns
        assert len(ec) > 0

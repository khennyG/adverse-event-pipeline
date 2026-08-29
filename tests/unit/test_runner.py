"""Tests for the vectorized signal detection runner.

The load-bearing property: the vectorized path must agree exactly with the
scalar reference implementations in frequentist.py and bayesian.py, and
the frequentist formulas must agree with scipy's independent
implementation of the same statistics.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp_stats

from src.signal_detection.bayesian import MGPSHyperparams, ebgm, information_component
from src.signal_detection.correction import benjamini_hochberg
from src.signal_detection.frequentist import ContingencyTable, prr, ror
from src.signal_detection.runner import PairCounts, build_pair_counts, run_all_methods


@pytest.fixture
def random_tables():
    rng = np.random.default_rng(42)
    n_pairs = 200
    a = rng.integers(3, 200, n_pairs)
    b = rng.integers(10, 5000, n_pairs)
    c = rng.integers(10, 5000, n_pairs)
    d = rng.integers(10_000, 500_000, n_pairs)
    return PairCounts(
        drug=np.array([f"DRUG_{i}" for i in range(n_pairs)], dtype=object),
        event=np.array([f"EVENT_{i}" for i in range(n_pairs)], dtype=object),
        a=a, b=b, c=c, d=d,
    )


class TestVectorizedAgainstScalar:
    """Vectorized results must match the scalar reference implementations."""

    def test_prr_and_ror_match_scalar(self, random_tables):
        out = run_all_methods(random_tables, fit_hyperparams=False)
        for i in range(0, len(out), 17):
            row = out.iloc[i]
            table = ContingencyTable(
                a=int(row["a"]), b=int(row["b"]), c=int(row["c"]), d=int(row["d"])
            )
            scalar_prr = prr(table)
            scalar_ror = ror(table)
            assert row["prr"] == pytest.approx(scalar_prr.point_estimate, rel=1e-3)
            assert row["prr_lower"] == pytest.approx(scalar_prr.lower_ci, rel=1e-2)
            assert row["ror"] == pytest.approx(scalar_ror.point_estimate, rel=1e-3)
            assert row["ror_lower"] == pytest.approx(scalar_ror.lower_ci, rel=1e-2)

    def test_ic_matches_scalar(self, random_tables):
        out = run_all_methods(random_tables, fit_hyperparams=False)
        for i in range(0, len(out), 23):
            row = out.iloc[i]
            table = ContingencyTable(
                a=int(row["a"]), b=int(row["b"]), c=int(row["c"]), d=int(row["d"])
            )
            scalar = information_component(table)
            assert row["ic"] == pytest.approx(scalar.point_estimate, abs=1e-3)
            assert row["ic025"] == pytest.approx(scalar.lower_ci, abs=1e-2)

    def test_ebgm_matches_scalar(self, random_tables):
        out = run_all_methods(random_tables, fit_hyperparams=False)
        hp = MGPSHyperparams()
        for i in range(0, len(out), 29):
            row = out.iloc[i]
            table = ContingencyTable(
                a=int(row["a"]), b=int(row["b"]), c=int(row["c"]), d=int(row["d"])
            )
            scalar = ebgm(table, hyperparams=hp)
            assert row["ebgm"] == pytest.approx(scalar.point_estimate, rel=1e-3)
            assert row["eb05"] == pytest.approx(scalar.lower_ci, rel=1e-2)


class TestAgainstScipy:
    """Yates chi-squared must agree with scipy's independent implementation."""

    def test_chi2_matches_scipy(self, random_tables):
        out = run_all_methods(random_tables, fit_hyperparams=False)
        for i in range(0, len(out), 31):
            row = out.iloc[i]
            observed = [[row["a"], row["b"]], [row["c"], row["d"]]]
            chi2_ref, p_ref, _, _ = sp_stats.chi2_contingency(observed, correction=True)
            assert row["chi2"] == pytest.approx(chi2_ref, rel=1e-6)
            assert row["p_value"] == pytest.approx(p_ref, abs=1e-9)


class TestBenjaminiHochberg:
    def test_reference_example(self):
        # Hand-worked example: adjusted p = min_{j>=i}(m * p_j / j)
        p = np.array([0.01, 0.04, 0.03, 0.005])
        adjusted = benjamini_hochberg(p)
        # sorted: 0.005(1), 0.01(2), 0.03(3), 0.04(4)
        # raw: 0.02, 0.02, 0.04, 0.04 -> step-up mins: 0.02, 0.02, 0.04, 0.04
        assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.02])

    def test_monotone_and_bounded(self):
        rng = np.random.default_rng(7)
        p = rng.uniform(0, 1, 500)
        adjusted = benjamini_hochberg(p)
        assert (adjusted >= p - 1e-12).all()
        assert (adjusted <= 1.0).all()
        order = np.argsort(p)
        assert (np.diff(adjusted[order]) >= -1e-12).all()

    def test_nan_passthrough(self):
        p = np.array([0.01, np.nan, 0.5])
        adjusted = benjamini_hochberg(p)
        assert np.isnan(adjusted[1])
        assert not np.isnan(adjusted[0])


class TestBuildPairCounts:
    @pytest.fixture
    def flat(self):
        return pd.DataFrame({
            "caseid": ["1", "1", "2", "3", "3", "4", "5", "6"],
            "ingredient": ["ASPIRIN", "ASPIRIN", "ASPIRIN", "ASPIRIN",
                           "METFORMIN", "METFORMIN", "ASPIRIN", "IBUPROFEN"],
            "pt": ["HEADACHE", "NAUSEA", "HEADACHE", "HEADACHE",
                   "NAUSEA", "NAUSEA", "HEADACHE", "RASH"],
        })

    def test_case_level_counting(self, flat):
        counts = build_pair_counts(flat, min_count=1)
        idx = {(d, e): i for i, (d, e) in enumerate(zip(counts.drug, counts.event, strict=False))}
        i = idx[("ASPIRIN", "HEADACHE")]
        # Cases 1, 2, 3, 5 have aspirin+headache
        assert counts.a[i] == 4
        # b: aspirin cases without headache = none (case 1 has both PTs)
        assert counts.b[i] == 0
        # n across all pairs is the total case count
        assert (counts.a[i] + counts.b[i] + counts.c[i] + counts.d[i]) == 6

    def test_min_count_filter(self, flat):
        counts = build_pair_counts(flat, min_count=3)
        pairs = set(zip(counts.drug, counts.event, strict=False))
        assert ("ASPIRIN", "HEADACHE") in pairs
        assert ("IBUPROFEN", "RASH") not in pairs


class TestSignalFlags:
    def test_flags_follow_published_rules(self, random_tables):
        out = run_all_methods(random_tables, fit_hyperparams=False)
        prr_rule = (out["prr"] >= 2.0) & (out["chi2"] >= 4.0) & (out["n_reports"] >= 3)
        assert (out["signal_prr"] == prr_rule).all()
        ror_rule = (out["ror_lower"] > 1.0) & (out["n_reports"] >= 3)
        assert (out["signal_ror"] == ror_rule).all()

    def test_method_count_range(self, random_tables):
        out = run_all_methods(random_tables, fit_hyperparams=False)
        assert out["n_methods_signal"].between(0, 4).all()


class TestTruncatedMGPSFit:
    """Fitting on thresholded pairs must use the truncated likelihood.

    Simulate counts from a known Gamma-mixture prior, keep only pairs with
    n >= 3 (as the pipeline does), and fit both ways. The corrected fit
    must recover the true prior mean; the naive fit overshoots because
    thresholding selects the disproportionate pairs.
    """

    def test_truncation_correction_recovers_prior(self):
        from src.signal_detection.bayesian import MGPSHyperparams, fit_mgps_hyperparams

        rng = np.random.default_rng(11)
        true = MGPSHyperparams(alpha1=0.7, beta1=0.7, alpha2=3.0, beta2=1.5, w=0.4)
        n_pairs = 40_000
        e = rng.lognormal(mean=0.0, sigma=1.5, size=n_pairs)
        comp = rng.random(n_pairs) < true.w
        lam = np.where(
            comp,
            rng.gamma(true.alpha1, 1 / true.beta1, n_pairs),
            rng.gamma(true.alpha2, 1 / true.beta2, n_pairs),
        )
        n = rng.poisson(lam * e)

        keep = n >= 3
        true_mean = true.w * true.alpha1 / true.beta1 + (1 - true.w) * true.alpha2 / true.beta2

        def prior_mean(hp):
            return hp.w * hp.alpha1 / hp.beta1 + (1 - hp.w) * hp.alpha2 / hp.beta2

        corrected = fit_mgps_hyperparams(n[keep], e[keep], min_count=3)
        naive = fit_mgps_hyperparams(n[keep], e[keep], min_count=0)

        corrected_err = abs(np.log(prior_mean(corrected) / true_mean))
        naive_err = abs(np.log(prior_mean(naive) / true_mean))

        # The corrected fit lands near the truth; the naive fit is biased
        # upward and worse.
        assert prior_mean(corrected) == pytest.approx(true_mean, rel=0.35)
        assert naive_err > corrected_err

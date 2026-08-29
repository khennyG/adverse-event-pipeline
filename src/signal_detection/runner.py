"""Vectorized signal detection over every drug-event pair at once.

The scalar functions in frequentist.py and bayesian.py document each
method and serve the API's single-pair endpoints, but scoring a full FAERS
database means hundreds of thousands of 2x2 tables. This module computes
all methods as numpy array operations over the whole pair set:

  PRR + 95% CI + Yates chi-squared     (Evans 2001 signal rule)
  ROR + 95% CI                          (lower CI > 1 rule)
  BCPNN IC + IC025/IC975                (Norén 2006 closed-form posterior)
  MGPS EBGM + EB05/EB95                 (DuMouchel 1999, hyperparameters
                                         fitted on the observed database)
  Benjamini-Hochberg FDR                (on the chi-squared p-values)

The output is one tidy row per pair with every method's score, interval,
and signal flag, which is what the marts, the API, and the notebooks all
consume.

The math here must agree exactly with the scalar implementations; the test
suite cross-checks both paths on the same tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats as sp_stats
from scipy.special import digamma

from .bayesian import MGPSHyperparams, fit_mgps_hyperparams
from .correction import benjamini_hochberg

Z95 = 1.959963984540054  # exact 97.5th percentile of the standard normal


@dataclass
class PairCounts:
    """Contingency cells for all pairs as aligned arrays."""

    drug: np.ndarray   # object array of ingredient names
    event: np.ndarray  # object array of PT names
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray

    @property
    def n(self) -> np.ndarray:
        return self.a + self.b + self.c + self.d

    @property
    def expected(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.a + self.b) * (self.a + self.c) / self.n


def build_pair_counts(
    flat: pd.DataFrame,
    drug_col: str = "ingredient",
    event_col: str = "pt",
    case_col: str = "caseid",
    min_count: int = 3,
) -> PairCounts:
    """Build every 2x2 table from the flat case-drug-event table.

    Counts are case-level: a case reporting the same pair twice (two
    suspect formulations of one ingredient, say) counts once.
    """
    total_cases = flat[case_col].nunique()

    pair = (
        flat.groupby([drug_col, event_col], observed=True)[case_col]
        .nunique()
        .reset_index(name="a")
    )
    drug_totals = flat.groupby(drug_col, observed=True)[case_col].nunique()
    event_totals = flat.groupby(event_col, observed=True)[case_col].nunique()

    pair = pair[pair["a"] >= min_count]
    a = pair["a"].to_numpy(dtype=np.int64)
    drug_n = pair[drug_col].map(drug_totals).to_numpy(dtype=np.int64)
    event_n = pair[event_col].map(event_totals).to_numpy(dtype=np.int64)

    b = drug_n - a
    c = event_n - a
    d = total_cases - a - b - c

    logger.info(
        f"Contingency: {len(pair):,} pairs with a >= {min_count} "
        f"({flat[drug_col].nunique():,} drugs x {flat[event_col].nunique():,} events, "
        f"{total_cases:,} cases)"
    )
    return PairCounts(
        drug=pair[drug_col].to_numpy(),
        event=pair[event_col].to_numpy(),
        a=a, b=b, c=c, d=np.maximum(d, 0),
    )


def run_all_methods(
    counts: PairCounts,
    fit_hyperparams: bool = True,
    fdr_alpha: float = 0.05,
    min_count: int = 3,
    fit_counts: PairCounts | None = None,
    fit_min_count: int = 1,
    fit_sample: int = 400_000,
    rng_seed: int = 20240101,
) -> pd.DataFrame:
    """Score every pair with every method; returns one tidy row per pair."""
    a = counts.a.astype(float)
    b = counts.b.astype(float)
    c = counts.c.astype(float)
    d = counts.d.astype(float)
    n = a + b + c + d
    expected = counts.expected

    out = pd.DataFrame({
        "drug": counts.drug,
        "event": counts.event,
        "a": counts.a, "b": counts.b, "c": counts.c, "d": counts.d,
        "n_reports": counts.a,
        "expected": expected,
    })

    with np.errstate(divide="ignore", invalid="ignore"):
        # --- PRR ------------------------------------------------------
        prr = (a / (a + b)) / (c / (c + d))
        se_ln_prr = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
        out["prr"] = prr
        out["prr_lower"] = np.exp(np.log(prr) - Z95 * se_ln_prr)
        out["prr_upper"] = np.exp(np.log(prr) + Z95 * se_ln_prr)

        # --- Yates chi-squared ---------------------------------------
        chi2_num = n * (np.abs(a * d - b * c) - n / 2) ** 2
        chi2_den = (a + b) * (c + d) * (a + c) * (b + d)
        chi2 = np.where(chi2_den > 0, chi2_num / chi2_den, 0.0)
        out["chi2"] = chi2
        out["p_value"] = sp_stats.chi2.sf(chi2, df=1)

        # --- ROR ------------------------------------------------------
        ror = (a * d) / (b * c)
        se_ln_ror = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        out["ror"] = ror
        out["ror_lower"] = np.exp(np.log(ror) - Z95 * se_ln_ror)
        out["ror_upper"] = np.exp(np.log(ror) + Z95 * se_ln_ror)

        # --- BCPNN IC (Norén 2006 closed-form posterior) --------------
        alpha1 = alpha2 = alpha12 = 0.5
        n_adj = n + alpha1 + alpha2 + alpha12
        e_drug = (a + b + alpha1) / n_adj
        e_event = (a + c + alpha2) / n_adj
        e_joint = (a + alpha12) / n_adj
        ic = np.log2(e_joint / (e_drug * e_event))
        var_ic = (1 / np.log(2) ** 2) * (
            (e_joint * (1 - e_joint)) / ((n_adj + 1) * e_joint**2)
            + (e_drug * (1 - e_drug)) / ((n_adj + 1) * e_drug**2)
            + (e_event * (1 - e_event)) / ((n_adj + 1) * e_event**2)
        )
        sd_ic = np.sqrt(np.maximum(var_ic, 1e-12))
        out["ic"] = ic
        out["ic025"] = ic - Z95 * sd_ic
        out["ic975"] = ic + Z95 * sd_ic

    # --- MGPS ---------------------------------------------------------
    # The prior is fitted on the widest available pair population
    # (ideally every pair with n >= 1, passed as fit_counts) with the
    # matching truncated likelihood, then applied to the scored pairs.
    # Fitting only on the n >= 3 scored set is not identifiable even with
    # truncation correction: the MLE drifts to a degenerate no-shrinkage
    # prior, which the box bounds in fit_mgps_hyperparams reject.
    if fit_hyperparams and len(a) >= 100:
        source = fit_counts if fit_counts is not None else counts
        source_min = fit_min_count if fit_counts is not None else min_count
        fit_n, fit_e = source.a, source.expected
        if len(fit_n) > fit_sample:
            idx = np.random.default_rng(rng_seed).choice(
                len(fit_n), size=fit_sample, replace=False
            )
            fit_n, fit_e = fit_n[idx], fit_e[idx]
        hp = fit_mgps_hyperparams(fit_n, fit_e, min_count=source_min)
        logger.info(
            f"MGPS prior fitted on {len(fit_n):,} pairs (n >= {source_min}): "
            f"Gamma({hp.alpha1:.3f},{hp.beta1:.3f}) w={hp.w:.3f} / "
            f"Gamma({hp.alpha2:.3f},{hp.beta2:.3f})"
        )
    else:
        hp = MGPSHyperparams()
    ebgm, eb05, eb95, q = _mgps_batch(counts.a.astype(float), expected, hp)
    out["ebgm"] = ebgm
    out["eb05"] = eb05
    out["eb95"] = eb95

    # --- Multiple testing correction ----------------------------------
    out["p_adjusted"] = benjamini_hochberg(out["p_value"].to_numpy())
    out["fdr_significant"] = out["p_adjusted"] < fdr_alpha

    # --- Signal flags (published decision rules) ----------------------
    min_n = out["n_reports"] >= 3
    out["signal_prr"] = (out["prr"] >= 2.0) & (out["chi2"] >= 4.0) & min_n
    out["signal_ror"] = (out["ror_lower"] > 1.0) & min_n
    out["signal_ic"] = (out["ic025"] > 0.0) & min_n
    out["signal_ebgm"] = (out["eb05"] >= 1.0) & (out["ebgm"] >= 2.0) & min_n
    out["n_methods_signal"] = (
        out[["signal_prr", "signal_ror", "signal_ic", "signal_ebgm"]].sum(axis=1)
    )

    out = out.replace([np.inf, -np.inf], np.nan)
    logger.info(
        f"Scored {len(out):,} pairs: "
        f"PRR {int(out['signal_prr'].sum()):,} | ROR {int(out['signal_ror'].sum()):,} | "
        f"IC {int(out['signal_ic'].sum()):,} | EBGM {int(out['signal_ebgm'].sum()):,} | "
        f"all four {int((out['n_methods_signal'] == 4).sum()):,}"
    )
    return out


def _mgps_batch(
    n: np.ndarray, e: np.ndarray, hp: MGPSHyperparams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized MGPS posterior: EBGM, EB05, EB95, and mixture weight Q.

    Posterior per pair is Q*Gamma(a1+n, b1+E) + (1-Q)*Gamma(a2+n, b2+E).
    EB quantiles are found by bisection on the mixture CDF, vectorized
    across all pairs simultaneously.
    """
    from scipy.special import gammaln

    valid = e > 0
    e_safe = np.where(valid, e, 1.0)

    def log_nb(alpha: float, beta: float) -> np.ndarray:
        p = beta / (beta + e_safe)
        return (
            gammaln(alpha + n) - gammaln(n + 1) - gammaln(alpha)
            + alpha * np.log(p) + n * np.log1p(-p)
        )

    log_w1 = np.log(hp.w) + log_nb(hp.alpha1, hp.beta1)
    log_w2 = np.log(1 - hp.w) + log_nb(hp.alpha2, hp.beta2)
    m = np.maximum(log_w1, log_w2)
    q = np.exp(log_w1 - m) / (np.exp(log_w1 - m) + np.exp(log_w2 - m))

    a1, b1 = hp.alpha1 + n, hp.beta1 + e_safe
    a2, b2 = hp.alpha2 + n, hp.beta2 + e_safe

    e_log_lambda = q * (digamma(a1) - np.log(b1)) + (1 - q) * (digamma(a2) - np.log(b2))
    ebgm = np.where(valid, np.exp(e_log_lambda), np.nan)

    def mixture_cdf(x: np.ndarray) -> np.ndarray:
        return q * sp_stats.gamma.cdf(x, a=a1, scale=1 / b1) + (1 - q) * sp_stats.gamma.cdf(
            x, a=a2, scale=1 / b2
        )

    def quantile(p: float) -> np.ndarray:
        lo = np.full_like(n, 1e-10)
        hi = np.full_like(n, 10.0)
        # Expand hi until the CDF brackets p everywhere (EBGM can exceed 10)
        for _ in range(20):
            need = mixture_cdf(hi) < p
            if not need.any():
                break
            hi = np.where(need, hi * 4, hi)
        for _ in range(60):
            mid = (lo + hi) / 2
            below = mixture_cdf(mid) < p
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return (lo + hi) / 2

    eb05 = np.where(valid, quantile(0.05), np.nan)
    eb95 = np.where(valid, quantile(0.95), np.nan)
    return ebgm, eb05, eb95, q

"""Bayesian disproportionality measures for pharmacovigilance signal detection.

Implements the Bayesian Confidence Propagation Neural Network (BCPNN) Information
Component and the Multi-item Gamma Poisson Shrinker (MGPS / EBGM). These are the
methods used by the WHO (Uppsala Monitoring Centre) and the FDA respectively.

BCPNN / Information Component (IC):
  IC = log2(P(drug, event) / (P(drug) * P(event)))
  The IC measures how much more (or less) a drug-event pair co-occurs relative
  to statistical independence. The posterior is estimated with conjugate Beta
  priors on the marginal probabilities and a Dirichlet prior on the joint.
  A signal is flagged when IC025 (the lower 2.5th percentile of the posterior)
  exceeds 0.

MGPS / Empirical Bayes Geometric Mean (EBGM):
  EBGM = E[lambda | n] where lambda ~ Mixture of two Gammas
  The observed count n for a drug-event pair is modeled as Poisson(E * lambda),
  where E is the expected count under independence. The prior on lambda is a
  mixture of two Gamma distributions whose hyperparameters are estimated from
  the full database via maximum likelihood (Empirical Bayes). EB05 is the 5th
  percentile of the posterior; a signal is flagged when EB05 >= 1 (conservative)
  or EBGM >= 2 (standard).

References:
  - Bate et al. (1998). A Bayesian neural network method for adverse drug
    reaction signal generation. Eur J Clin Pharmacol.
  - DuMouchel (1999). Bayesian data mining in large frequency tables. Am Stat.
  - Szarfman et al. (2002). Use of screening algorithms and computer systems
    to efficiently signal higher-than-expected combinations of drugs and events
    in the US FDA's spontaneous reports database. Drug Safety.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sp_stats
from scipy.optimize import minimize
from scipy.special import gammaln

from .frequentist import ContingencyTable, SignalResult

# ---------------------------------------------------------------------------
# BCPNN – Information Component
# ---------------------------------------------------------------------------

@dataclass
class BCPNNParams:
    """Hyperparameters for the BCPNN prior (pseudo-counts)."""
    alpha1: float = 0.5   # prior pseudo-count for drug
    alpha2: float = 0.5   # prior pseudo-count for event
    alpha12: float = 0.5  # prior pseudo-count for drug-event joint


def information_component(
    table: ContingencyTable,
    drug: str = "",
    event: str = "",
    params: BCPNNParams | None = None,
) -> SignalResult:
    """Compute the Information Component (IC) with credibility interval.

    Uses the closed-form posterior moments of IC derived by Noren et al. (2006).

    The posterior IC is approximately normal with:
      E[IC]   = log2(q) where q = E[p_joint] / (E[p_drug] * E[p_event])
      Var[IC] ≈ (1/ln(2))^2 * (Var[p_joint]/E[p_joint]^2
                 + Var[p_drug]/E[p_drug]^2 + Var[p_event]/E[p_event]^2)

    IC025 < 0 means no signal; IC025 >= 0 is a signal.
    """
    if params is None:
        params = BCPNNParams()

    n = table.n
    if n == 0:
        return _empty_bcpnn_result(drug, event, table)

    a, b, c, _d = table.a, table.b, table.c, table.d

    # Posterior parameters (adding pseudo-counts)
    n_adj = n + params.alpha1 + params.alpha2 + params.alpha12

    # Expected values of marginal and joint probabilities under Dirichlet posterior
    e_drug = (a + b + params.alpha1) / n_adj
    e_event = (a + c + params.alpha2) / n_adj
    e_joint = (a + params.alpha12) / n_adj

    if e_drug <= 0 or e_event <= 0 or e_joint <= 0:
        return _empty_bcpnn_result(drug, event, table)

    # Variances under independent Beta posteriors (approximation)
    var_drug = (e_drug * (1 - e_drug)) / (n_adj + 1)
    var_event = (e_event * (1 - e_event)) / (n_adj + 1)
    var_joint = (e_joint * (1 - e_joint)) / (n_adj + 1)

    # IC point estimate
    ic_value = math.log2(e_joint / (e_drug * e_event))

    # Variance of IC (delta method on log2 scale)
    ln2_inv_sq = 1.0 / (math.log(2) ** 2)
    var_ic = ln2_inv_sq * (
        var_joint / (e_joint ** 2)
        + var_drug / (e_drug ** 2)
        + var_event / (e_event ** 2)
    )
    sd_ic = math.sqrt(max(var_ic, 1e-12))

    # 95% credibility interval
    ic025 = ic_value - 1.96 * sd_ic
    ic975 = ic_value + 1.96 * sd_ic

    is_signal = ic025 > 0.0 and table.a >= 3

    return SignalResult(
        drug=drug, event=event, method="BCPNN",
        point_estimate=round(ic_value, 4),
        lower_ci=round(ic025, 4),
        upper_ci=round(ic975, 4),
        p_value=None,
        is_signal=is_signal,
        report_count=table.a,
        contingency=table,
    )


def _empty_bcpnn_result(drug: str, event: str, table: ContingencyTable) -> SignalResult:
    return SignalResult(
        drug=drug, event=event, method="BCPNN",
        point_estimate=0.0, lower_ci=0.0, upper_ci=0.0,
        p_value=None, is_signal=False, report_count=table.a,
        contingency=table,
    )


# ---------------------------------------------------------------------------
# MGPS – Multi-item Gamma Poisson Shrinker / EBGM
# ---------------------------------------------------------------------------

@dataclass
class MGPSHyperparams:
    """Hyperparameters for the two-component Gamma mixture prior.

    lambda ~ w * Gamma(alpha1, beta1) + (1-w) * Gamma(alpha2, beta2)

    Default values are a common starting point; in production these are
    estimated from the full database via EM or direct MLE.
    """
    alpha1: float = 0.2
    beta1: float = 0.1
    alpha2: float = 2.0
    beta2: float = 4.0
    w: float = 0.1  # mixing weight for first component


def ebgm(
    table: ContingencyTable,
    drug: str = "",
    event: str = "",
    hyperparams: MGPSHyperparams | None = None,
) -> SignalResult:
    """Compute the Empirical Bayes Geometric Mean (EBGM) and EB05.

    Given an observed count n and expected count E, the posterior on lambda is
    a mixture of two Gamma distributions:

      P(lambda | n, E) = Q * Gamma(alpha1+n, beta1+E) + (1-Q) * Gamma(alpha2+n, beta2+E)

    where Q is the updated mixing weight.

    EBGM = exp(E[log(lambda) | n, E])  (geometric mean of the posterior)
    EB05 = 5th percentile of the posterior mixture
    """
    if hyperparams is None:
        hyperparams = MGPSHyperparams()

    expected = table.expected
    n = table.a

    if expected <= 0 or n == 0:
        return _empty_ebgm_result(drug, event, table)

    a1, b1 = hyperparams.alpha1 + n, hyperparams.beta1 + expected
    a2, b2 = hyperparams.alpha2 + n, hyperparams.beta2 + expected

    # Updated mixing weight via Bayes rule
    log_w1 = (
        math.log(hyperparams.w)
        + _log_negative_binomial(n, hyperparams.alpha1, hyperparams.beta1, expected)
    )
    log_w2 = (
        math.log(1 - hyperparams.w)
        + _log_negative_binomial(n, hyperparams.alpha2, hyperparams.beta2, expected)
    )
    log_max = max(log_w1, log_w2)
    q = math.exp(log_w1 - log_max) / (
        math.exp(log_w1 - log_max) + math.exp(log_w2 - log_max)
    )

    # EBGM = exp(Q * E[log lambda | comp1] + (1-Q) * E[log lambda | comp2])
    # E[log lambda | Gamma(a,b)] = psi(a) - log(b), where psi is the digamma
    from scipy.special import digamma

    e_log_lambda = q * (digamma(a1) - math.log(b1)) + (1 - q) * (
        digamma(a2) - math.log(b2)
    )
    ebgm_value = math.exp(e_log_lambda)

    # EB05: 5th percentile of the mixture posterior (numerical inversion)
    eb05 = _mixture_gamma_quantile(0.05, q, a1, b1, a2, b2)
    eb95 = _mixture_gamma_quantile(0.95, q, a1, b1, a2, b2)

    is_signal = eb05 >= 1.0 and ebgm_value >= 2.0 and n >= 3

    return SignalResult(
        drug=drug, event=event, method="MGPS",
        point_estimate=round(ebgm_value, 4),
        lower_ci=round(eb05, 4),
        upper_ci=round(eb95, 4),
        p_value=None,
        is_signal=is_signal,
        report_count=n,
        contingency=table,
    )


def _log_negative_binomial(
    n: int, alpha: float, beta: float, e: float
) -> float:
    """Log-probability of observing n under NegBin(alpha, beta/(beta+E)).

    This is the marginal likelihood of n after integrating out lambda from
    Poisson(E*lambda) * Gamma(alpha, beta).
    """
    p = beta / (beta + e)
    return (
        gammaln(alpha + n)
        - gammaln(n + 1)
        - gammaln(alpha)
        + alpha * math.log(p)
        + n * math.log(1 - p)
    )


def _mixture_gamma_quantile(
    quantile: float,
    w: float,
    a1: float,
    b1: float,
    a2: float,
    b2: float,
    tol: float = 1e-8,
) -> float:
    """Find the q-th quantile of a two-component Gamma mixture via bisection.

    CDF(x) = w * Gamma_CDF(x; a1, scale=1/b1) + (1-w) * Gamma_CDF(x; a2, scale=1/b2)
    """
    lo, hi = 1e-10, 100.0

    # Expand upper bound if needed
    while _mixture_gamma_cdf(hi, w, a1, b1, a2, b2) < quantile and hi < 1e6:
        hi *= 10

    for _ in range(200):
        mid = (lo + hi) / 2
        cdf_mid = _mixture_gamma_cdf(mid, w, a1, b1, a2, b2)
        if abs(cdf_mid - quantile) < tol:
            return mid
        if cdf_mid < quantile:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _mixture_gamma_cdf(
    x: float, w: float, a1: float, b1: float, a2: float, b2: float
) -> float:
    """CDF of a two-component Gamma mixture at point x."""
    return (
        w * sp_stats.gamma.cdf(x, a=a1, scale=1.0 / b1)
        + (1 - w) * sp_stats.gamma.cdf(x, a=a2, scale=1.0 / b2)
    )


def _empty_ebgm_result(drug: str, event: str, table: ContingencyTable) -> SignalResult:
    return SignalResult(
        drug=drug, event=event, method="MGPS",
        point_estimate=0.0, lower_ci=0.0, upper_ci=0.0,
        p_value=None, is_signal=False, report_count=table.a,
        contingency=table,
    )


def fit_mgps_hyperparams(
    observed: np.ndarray,
    expected: np.ndarray,
    init: MGPSHyperparams | None = None,
    min_count: int = 0,
) -> MGPSHyperparams:
    """Estimate MGPS hyperparameters from the database via MLE.

    Fits the two-component Gamma mixture prior by maximizing the marginal
    log-likelihood sum_i log P(n_i | E_i, theta) over all drug-event pairs.

    When the input pairs were thresholded (only pairs with n >= min_count
    are observed, the usual situation in a FAERS screen), the likelihood
    must be truncation-corrected:

        P(n | n >= m) = P_mix(n) / P_mix(n >= m)

    Fitting the untruncated likelihood to thresholded data biases the
    prior badly upward, because conditioning on n >= 3 selects exactly the
    disproportionate pairs; the mixture then chases the selection effect
    instead of describing the database. This is the same correction the
    openEBGM reference implementation applies to thresholded data.

    Parameters
    ----------
    observed : array of observed counts (n_i) for each drug-event pair
    expected : array of expected counts (E_i)
    init : optional starting hyperparameters
    min_count : the threshold the pairs were selected with (0 = no
        truncation, i.e. the input really is every pair)

    Returns
    -------
    Fitted MGPSHyperparams
    """
    if init is None:
        init = MGPSHyperparams()

    n = np.asarray(observed, dtype=float)
    e = np.asarray(expected, dtype=float)
    valid = e > 0
    n, e = n[valid], e[valid]
    log_n_fact = gammaln(n + 1)

    def _log_nb_vec(alpha: float, beta: float, k: np.ndarray, log_k_fact) -> np.ndarray:
        """Vectorized NegBin(alpha, beta/(beta+E)) log-pmf at counts k."""
        p = beta / (beta + e)
        return (
            gammaln(alpha + k) - log_k_fact - gammaln(alpha)
            + alpha * np.log(p) + k * np.log1p(-p)
        )

    def neg_log_lik(params: np.ndarray) -> float:
        # Optimize in log space so the positivity constraint is structural,
        # not a penalty wall that Nelder-Mead has to feel its way around.
        log_a1, log_b1, log_a2, log_b2, logit_w = params
        # Loose box bounds: a shape or rate outside e^[-5, 5] is a
        # degenerate prior (a spike at zero or an effectively flat prior),
        # and the truncated likelihood surface can drift there instead of
        # describing the database. Reject rather than chase it.
        if max(abs(log_a1), abs(log_b1), abs(log_a2), abs(log_b2)) > 5.0:
            return 1e12
        a1, b1, a2, b2 = np.exp([log_a1, log_b1, log_a2, log_b2])
        w = 1.0 / (1.0 + math.exp(-logit_w))
        ll1 = _log_nb_vec(a1, b1, n, log_n_fact) + math.log(w)
        ll2 = _log_nb_vec(a2, b2, n, log_n_fact) + math.log(1 - w)
        total = np.logaddexp(ll1, ll2)

        if min_count > 0:
            # log P_mix(n >= m) per pair: subtract the mixture mass below m
            below = np.full_like(e, -np.inf)
            for k_int in range(min_count):
                k = np.full_like(e, float(k_int))
                lk_f = gammaln(k + 1)
                lk1 = _log_nb_vec(a1, b1, k, lk_f) + math.log(w)
                lk2 = _log_nb_vec(a2, b2, k, lk_f) + math.log(1 - w)
                below = np.logaddexp(below, np.logaddexp(lk1, lk2))
            # 1 - exp(below), stably; clip guards pairs where the mass
            # below the threshold is numerically 1
            log_tail = np.log1p(-np.exp(np.minimum(below, -1e-12)))
            total = total - log_tail

        return -float(total.sum())

    x0 = np.log([init.alpha1, init.beta1, init.alpha2, init.beta2])
    x0 = np.append(x0, math.log(init.w / (1 - init.w)))
    result = minimize(
        neg_log_lik, x0, method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-6},
    )

    log_a1, log_b1, log_a2, log_b2, logit_w = result.x
    return MGPSHyperparams(
        alpha1=math.exp(log_a1), beta1=math.exp(log_b1),
        alpha2=math.exp(log_a2), beta2=math.exp(log_b2),
        w=1.0 / (1.0 + math.exp(-logit_w)),
    )

"""Multiple testing correction for disproportionality screening.

A FAERS screen tests every drug-event pair simultaneously - hundreds of
thousands of hypotheses. At alpha = 0.05, pure chance would flag tens of
thousands of pairs. The Benjamini-Hochberg procedure controls the false
discovery rate: among the pairs it flags, the expected fraction of false
positives is at most alpha.

Procedure (Benjamini & Hochberg, 1995):
  1. Sort the m p-values ascending: p_(1) <= ... <= p_(m)
  2. Adjusted p_(i) = min over j >= i of ( m * p_(j) / j ), capped at 1
  3. Reject where adjusted p <= alpha

Step 2 is the step-up monotonicity enforcement: an adjusted p-value can
never be smaller than one further down the sorted list, which is what the
cumulative minimum from the tail computes.

Note the Bayesian methods (IC025, EB05) are not corrected: shrinkage
toward the null is their multiplicity control, which is precisely why
regulators favor them for open-ended screening.
"""

from __future__ import annotations

import numpy as np


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), preserving order.

    NaN p-values (degenerate tables) stay NaN and do not count toward m.
    """
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = ~np.isnan(p)
    m = int(valid.sum())
    if m == 0:
        return adjusted

    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    # Step-up: cumulative minimum from the largest p-value backwards
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)

    unsorted = np.empty(m)
    unsorted[order] = ranked
    adjusted[valid] = unsorted
    return adjusted

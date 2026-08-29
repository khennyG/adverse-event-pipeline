"""Frequentist disproportionality measures for pharmacovigilance signal detection.

Implements the Proportional Reporting Ratio (PRR), Reporting Odds Ratio (ROR),
and Yates' chi-squared test. These are the classical methods used by regulatory
agencies (particularly the UK's MHRA for PRR) to screen large spontaneous
reporting databases for drug-event pairs that occur more often than expected.

All methods operate on a 2x2 contingency table:

                    Event E    Not Event E
    Drug D            a            b          a+b
    Not Drug D        c            d          c+d
                     a+c          b+d          N

Where:
  a = reports with both Drug D and Event E
  b = reports with Drug D but not Event E
  c = reports with Event E but not Drug D
  d = reports with neither Drug D nor Event E
  N = total reports = a + b + c + d
"""

import math
from dataclasses import dataclass

from scipy import stats


@dataclass
class ContingencyTable:
    """A 2x2 contingency table for a single drug-event pair."""
    a: int  # drug + event
    b: int  # drug + not event
    c: int  # not drug + event
    d: int  # not drug + not event

    @property
    def n(self) -> int:
        return self.a + self.b + self.c + self.d

    @property
    def drug_total(self) -> int:
        return self.a + self.b

    @property
    def event_total(self) -> int:
        return self.a + self.c

    @property
    def expected(self) -> float:
        """Expected count of (drug, event) under independence."""
        return (self.drug_total * self.event_total) / self.n if self.n > 0 else 0.0


@dataclass
class SignalResult:
    """Result of a disproportionality calculation."""
    drug: str
    event: str
    method: str
    point_estimate: float
    lower_ci: float
    upper_ci: float
    p_value: float | None
    is_signal: bool
    report_count: int
    contingency: ContingencyTable


def prr(table: ContingencyTable, drug: str = "", event: str = "") -> SignalResult:
    """Proportional Reporting Ratio.

    PRR = (a / (a+b)) / (c / (c+d))

    Interpretation (Evans et al., 2001):
      Signal if PRR >= 2 AND chi-squared >= 4 AND a >= 3

    The 95% CI is computed on the log scale:
      ln(PRR) ± 1.96 * sqrt(1/a - 1/(a+b) + 1/c - 1/(c+d))
    """
    if table.a == 0 or table.c == 0 or table.drug_total == 0 or (table.c + table.d) == 0:
        return SignalResult(
            drug=drug, event=event, method="PRR",
            point_estimate=0.0, lower_ci=0.0, upper_ci=0.0,
            p_value=None, is_signal=False, report_count=table.a,
            contingency=table,
        )

    prop_drug = table.a / table.drug_total
    prop_nondrug = table.c / (table.c + table.d)
    prr_value = prop_drug / prop_nondrug

    # Log-scale CI
    se_ln = math.sqrt(
        1 / table.a - 1 / table.drug_total + 1 / table.c - 1 / (table.c + table.d)
    )
    ln_prr = math.log(prr_value)
    lower = math.exp(ln_prr - 1.96 * se_ln)
    upper = math.exp(ln_prr + 1.96 * se_ln)

    # Chi-squared for signal determination
    chi2, p_value = _yates_chi_squared(table)

    is_signal = prr_value >= 2.0 and chi2 >= 4.0 and table.a >= 3

    return SignalResult(
        drug=drug, event=event, method="PRR",
        point_estimate=round(prr_value, 4),
        lower_ci=round(lower, 4),
        upper_ci=round(upper, 4),
        p_value=round(p_value, 6) if p_value else None,
        is_signal=is_signal,
        report_count=table.a,
        contingency=table,
    )


def ror(table: ContingencyTable, drug: str = "", event: str = "") -> SignalResult:
    """Reporting Odds Ratio.

    ROR = (a/b) / (c/d) = (a*d) / (b*c)

    Signal if the lower bound of the 95% CI exceeds 1.

    The 95% CI is computed on the log scale:
      ln(ROR) ± 1.96 * sqrt(1/a + 1/b + 1/c + 1/d)
    """
    if table.a == 0 or table.b == 0 or table.c == 0 or table.d == 0:
        return SignalResult(
            drug=drug, event=event, method="ROR",
            point_estimate=0.0, lower_ci=0.0, upper_ci=0.0,
            p_value=None, is_signal=False, report_count=table.a,
            contingency=table,
        )

    ror_value = (table.a * table.d) / (table.b * table.c)

    se_ln = math.sqrt(1 / table.a + 1 / table.b + 1 / table.c + 1 / table.d)
    ln_ror = math.log(ror_value)
    lower = math.exp(ln_ror - 1.96 * se_ln)
    upper = math.exp(ln_ror + 1.96 * se_ln)

    is_signal = lower > 1.0 and table.a >= 3

    return SignalResult(
        drug=drug, event=event, method="ROR",
        point_estimate=round(ror_value, 4),
        lower_ci=round(lower, 4),
        upper_ci=round(upper, 4),
        p_value=None,
        is_signal=is_signal,
        report_count=table.a,
        contingency=table,
    )


def _yates_chi_squared(table: ContingencyTable) -> tuple[float, float]:
    """Yates' corrected chi-squared test for a 2x2 table.

    chi2 = N * (|ad - bc| - N/2)^2 / ((a+b)(c+d)(a+c)(b+d))
    """
    n = table.n
    if n == 0:
        return 0.0, 1.0

    numerator = n * (abs(table.a * table.d - table.b * table.c) - n / 2) ** 2
    denominator = table.drug_total * (table.c + table.d) * table.event_total * (table.b + table.d)

    if denominator == 0:
        return 0.0, 1.0

    chi2 = numerator / denominator
    p_value = 1 - stats.chi2.cdf(chi2, df=1)
    return chi2, p_value

"""Convert signal result rows to API models."""

from __future__ import annotations

import math

import pandas as pd

from .models import CaseRecord, ContingencyCells, SignalRecord


def _clean(value):
    """NaN/inf -> None so JSON stays valid."""
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def to_signal_record(row: pd.Series) -> SignalRecord:
    n = int(row["a"] + row["b"] + row["c"] + row["d"])
    return SignalRecord(
        drug=row["drug"],
        event=row["event"],
        soc_name=_clean(row.get("soc_name")),
        n_reports=int(row["n_reports"]),
        contingency=ContingencyCells(
            a=int(row["a"]), b=int(row["b"]), c=int(row["c"]), d=int(row["d"]),
            n=n, expected=float(row["expected"]),
        ),
        prr=_clean(row.get("prr")),
        prr_lower=_clean(row.get("prr_lower")),
        prr_upper=_clean(row.get("prr_upper")),
        chi2=_clean(row.get("chi2")),
        p_value=_clean(row.get("p_value")),
        p_adjusted=_clean(row.get("p_adjusted")),
        ror=_clean(row.get("ror")),
        ror_lower=_clean(row.get("ror_lower")),
        ror_upper=_clean(row.get("ror_upper")),
        ic=_clean(row.get("ic")),
        ic025=_clean(row.get("ic025")),
        ic975=_clean(row.get("ic975")),
        ebgm=_clean(row.get("ebgm")),
        eb05=_clean(row.get("eb05")),
        eb95=_clean(row.get("eb95")),
        signal_prr=bool(row["signal_prr"]),
        signal_ror=bool(row["signal_ror"]),
        signal_ic=bool(row["signal_ic"]),
        signal_ebgm=bool(row["signal_ebgm"]),
        n_methods_signal=int(row["n_methods_signal"]),
        fdr_significant=bool(row["fdr_significant"]),
    )


def _as_list(value) -> list[str]:
    """DuckDB list columns arrive as numpy arrays, whose truthiness is
    ambiguous; treat None/NaN as empty, everything else as a list."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    return [str(v) for v in value]


def to_case_record(row: pd.Series) -> CaseRecord:
    return CaseRecord(
        caseid=str(row["caseid"]),
        quarter=str(row["quarter"]),
        age_years=_clean(row.get("age_years")),
        sex=_clean(row.get("sex")),
        reporter_country=_clean(row.get("reporter_country")),
        event_dt=_clean(row.get("event_dt")),
        serious_outcome=_clean(row.get("serious_outcome")),
        all_suspect_drugs=_as_list(row.get("all_suspect_drugs")),
        all_reactions=_as_list(row.get("all_reactions")),
    )

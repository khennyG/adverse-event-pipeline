"""Stratified disproportionality analysis and confounding checks.

A crude 2x2 table pools every report, so a drug given mostly to elderly
patients inherits the elderly's background event profile (and vice versa).
Stratifying by age band and sex, then pooling with the Mantel-Haenszel
estimator, adjusts for this channeling.

Mantel-Haenszel pooled odds ratio across strata i:

    OR_MH = sum_i(a_i * d_i / n_i) / sum_i(b_i * c_i / n_i)

with the Robins-Breslow-Greenland variance for the log OR:

    Var(ln OR_MH) = sum(P_i R_i) / (2 (sum R_i)^2)
                  + sum(P_i S_i + Q_i R_i) / (2 sum R_i sum S_i)
                  + sum(Q_i S_i) / (2 (sum S_i)^2)

    where P_i = (a_i + d_i)/n_i, Q_i = (b_i + c_i)/n_i,
          R_i = a_i d_i / n_i,  S_i = b_i c_i / n_i

A crude/adjusted ratio far from 1 flags the pair as confounded by the
stratification variable: the crude signal partly reflects who takes the
drug, not what the drug does.

References:
  - Mantel & Haenszel (1959). JNCI.
  - Robins, Breslow & Greenland (1986). Biometrics.
  - Evans (2001) recommends age/sex stratification for PRR screening.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

Z95 = 1.959963984540054

AGE_BANDS = [0, 18, 45, 65, 75, 120]
AGE_LABELS = ["0-17", "18-44", "45-64", "65-74", "75+"]


def assign_strata(flat: pd.DataFrame, by: str = "age_sex") -> pd.Series:
    """Assign each row a stratum label from age band and/or sex.

    Unknown age or sex becomes its own stratum rather than being dropped:
    missingness in FAERS is not random, and discarding it would silently
    change the population being screened.
    """
    if by not in {"age", "sex", "age_sex"}:
        raise ValueError(f"Unsupported stratification: {by}")

    # fillna on the categorical, not astype(str).replace("nan", ...):
    # pandas 3 no longer stringifies NaN, so the replace silently misses
    age_band = (
        pd.cut(flat["age_years"], bins=AGE_BANDS, labels=AGE_LABELS, right=False)
        .cat.add_categories("age-unknown")
        .fillna("age-unknown")
        .astype(str)
    )
    sex = flat["sex"].fillna("U").str.upper().where(lambda s: s.isin(["M", "F"]), "U")

    if by == "age":
        return age_band
    if by == "sex":
        return sex
    return age_band.str.cat(sex, sep="/")


def stratum_tables(
    flat: pd.DataFrame,
    drug: str,
    event: str,
    strata: pd.Series,
    drug_col: str = "ingredient",
    event_col: str = "pt",
    case_col: str = "caseid",
) -> pd.DataFrame:
    """Per-stratum 2x2 cells for one drug-event pair.

    Cases are assigned to a stratum by their first row; a case's stratum
    is a property of the patient, not of any particular drug-event row.
    """
    df = flat[[case_col, drug_col, event_col]].copy()
    df["stratum"] = strata.values

    case_stratum = df.groupby(case_col)["stratum"].first()
    has_drug = df[df[drug_col] == drug].groupby(case_col).size() > 0
    has_event = df[df[event_col] == event].groupby(case_col).size() > 0

    cases = pd.DataFrame({"stratum": case_stratum})
    cases["drug"] = cases.index.map(has_drug).fillna(False)
    cases["event"] = cases.index.map(has_event).fillna(False)

    grouped = cases.groupby("stratum", observed=True).apply(
        lambda g: pd.Series({
            "a": int((g["drug"] & g["event"]).sum()),
            "b": int((g["drug"] & ~g["event"]).sum()),
            "c": int((~g["drug"] & g["event"]).sum()),
            "d": int((~g["drug"] & ~g["event"]).sum()),
        }),
        include_groups=False,
    )
    return grouped.reset_index()


def mantel_haenszel_ror(tables: pd.DataFrame) -> dict:
    """Pooled MH odds ratio with RBG 95% CI over per-stratum 2x2 tables.

    Strata with an empty margin contribute nothing to the sums, which is
    the standard MH behavior (they carry no information about the OR).
    """
    a = tables["a"].to_numpy(float)
    b = tables["b"].to_numpy(float)
    c = tables["c"].to_numpy(float)
    d = tables["d"].to_numpy(float)
    n = a + b + c + d
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(n > 0, a * d / n, 0.0)
        s = np.where(n > 0, b * c / n, 0.0)
        p = np.where(n > 0, (a + d) / n, 0.0)
        q = np.where(n > 0, (b + c) / n, 0.0)

    sum_r, sum_s = r.sum(), s.sum()
    if sum_r == 0 or sum_s == 0:
        return {"or_mh": np.nan, "lower": np.nan, "upper": np.nan, "strata_used": 0}

    or_mh = sum_r / sum_s
    var_ln = (
        (p * r).sum() / (2 * sum_r**2)
        + ((p * s + q * r).sum()) / (2 * sum_r * sum_s)
        + (q * s).sum() / (2 * sum_s**2)
    )
    se = np.sqrt(var_ln)
    return {
        "or_mh": float(or_mh),
        "lower": float(np.exp(np.log(or_mh) - Z95 * se)),
        "upper": float(np.exp(np.log(or_mh) + Z95 * se)),
        "strata_used": int(((r > 0) | (s > 0)).sum()),
    }


def confounding_screen(
    flat: pd.DataFrame,
    signals: pd.DataFrame,
    by: str = "age_sex",
    top_n: int = 100,
    ratio_threshold: float = 1.5,
) -> pd.DataFrame:
    """Compare crude vs MH-adjusted ROR for the strongest signals.

    Returns one row per screened pair with crude ROR, adjusted ROR, their
    ratio, and a `confounded` flag when the crude estimate is more than
    `ratio_threshold` times the adjusted one (in either direction).

    The per-pair cell counts are computed with bincount over precomputed
    case-level arrays, not per-pair groupbys: on a multi-quarter database
    (tens of millions of flat rows) the difference is minutes versus hours.
    """
    screened = signals.nlargest(top_n, "ebgm")

    # One pass over the flat table to build case-level structures
    strata = assign_strata(flat, by=by)
    case_stratum = (
        pd.DataFrame({"caseid": flat["caseid"], "stratum": strata})
        .groupby("caseid", sort=False)["stratum"]
        .first()
    )
    codes, stratum_labels = pd.factorize(case_stratum)
    n_strata = len(stratum_labels)
    case_index = pd.Index(case_stratum.index)

    wanted_drugs = set(screened["drug"])
    wanted_events = set(screened["event"])
    drug_cases = {
        d: case_index.get_indexer_for(g.unique())
        for d, g in flat.loc[flat["ingredient"].isin(wanted_drugs)]
        .groupby("ingredient", sort=False)["caseid"]
    }
    event_cases = {
        e: case_index.get_indexer_for(g.unique())
        for e, g in flat.loc[flat["pt"].isin(wanted_events)]
        .groupby("pt", sort=False)["caseid"]
    }

    rows = []
    for _, sig in screened.iterrows():
        has_drug = np.zeros(len(case_index), dtype=bool)
        has_drug[drug_cases.get(sig["drug"], [])] = True
        has_event = np.zeros(len(case_index), dtype=bool)
        has_event[event_cases.get(sig["event"], [])] = True

        tables = pd.DataFrame({
            "stratum": stratum_labels,
            "a": np.bincount(codes[has_drug & has_event], minlength=n_strata),
            "b": np.bincount(codes[has_drug & ~has_event], minlength=n_strata),
            "c": np.bincount(codes[~has_drug & has_event], minlength=n_strata),
            "d": np.bincount(codes[~has_drug & ~has_event], minlength=n_strata),
        })
        mh = mantel_haenszel_ror(tables)
        crude = sig["ror"]
        ratio = crude / mh["or_mh"] if mh["or_mh"] and not np.isnan(mh["or_mh"]) else np.nan
        rows.append({
            "drug": sig["drug"],
            "event": sig["event"],
            "n_reports": sig["n_reports"],
            "ror_crude": crude,
            "ror_mh": mh["or_mh"],
            "ror_mh_lower": mh["lower"],
            "ror_mh_upper": mh["upper"],
            "crude_adjusted_ratio": ratio,
            "strata_used": mh["strata_used"],
            "confounded": bool(
                not np.isnan(ratio) and (ratio > ratio_threshold or ratio < 1 / ratio_threshold)
            ),
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        logger.info(
            f"Confounding screen ({by}): {int(result['confounded'].sum())}/{len(result)} "
            f"of the top {top_n} signals shift more than {ratio_threshold}x after adjustment"
        )
    return result

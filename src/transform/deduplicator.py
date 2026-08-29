"""Case-level deduplication for FAERS spontaneous reports.

FAERS contains substantial duplication for two distinct reasons, handled by
two distinct steps:

1. Follow-up versions. A case accumulates follow-up reports over time. The
   FDA groups them under one `caseid` with an incrementing `caseversion`
   (legacy AERS: one `case` with multiple ISRs). Keeping anything other
   than the latest version double-counts the case.

2. True duplicates. The same real-world event can enter FAERS under
   different caseids when the manufacturer, the physician, and the patient
   each file a report. These inflate the `a` cell of the contingency table
   and manufacture false signals, so they are removed probabilistically by
   matching on a fingerprint of the report's content.

The fingerprint deliberately includes the clinical content of the report
(the set of suspect drugs and the set of reaction terms), not just
demographics. Demographics alone (age bucket, sex, month, country) collide
constantly at FAERS scale - every report for a 65-74 year old US female in
the same month would collapse into one - which silently deletes real cases
and biases every downstream count. Two reports only merge when the same
patient profile AND the same suspect drugs AND the same reactions appear.

References:
  - Norén et al. (2007). Duplicate detection in adverse drug reaction
    surveillance. Data Mining and Knowledge Discovery.
  - FDA FAERS quarterly data file documentation (case versioning).
"""

from __future__ import annotations

import hashlib

import pandas as pd
from loguru import logger


def deduplicate_by_version(demo: pd.DataFrame) -> pd.DataFrame:
    """Keep only the latest version of each FAERS case.

    Sorts by (caseversion, primaryid) within each caseid and keeps the last
    row. The primaryid tie-break matters for legacy AERS quarters, where a
    synthetic caseversion of 0 is shared by all versions and the highest
    ISR is the most recent submission.
    """
    if "caseid" not in demo.columns:
        logger.warning("No caseid column; skipping version dedup")
        return demo

    before = len(demo)
    demo = demo.copy()

    if "caseversion" in demo.columns:
        demo["_ver"] = pd.to_numeric(demo["caseversion"], errors="coerce").fillna(0)
    else:
        demo["_ver"] = 0
    demo["_pid"] = pd.to_numeric(demo.get("primaryid"), errors="coerce").fillna(0)

    deduped = (
        demo.sort_values(["caseid", "_ver", "_pid"])
        .drop_duplicates(subset="caseid", keep="last")
        .drop(columns=["_ver", "_pid"])
        .reset_index(drop=True)
    )

    logger.info(
        f"Version dedup: {before:,} -> {len(deduped):,} reports "
        f"({before - len(deduped):,} superseded versions removed)"
    )
    return deduped


def _fingerprint_parts(
    demo: pd.DataFrame,
    drug: pd.DataFrame | None,
    reac: pd.DataFrame | None,
) -> pd.DataFrame:
    """Assemble the per-report fingerprint fields, indexed like `demo`.

    Fields: sex, age decade, event year-month, reporter country, sorted
    suspect drug names, sorted reaction PTs.
    """
    parts = pd.DataFrame(index=demo.index)

    parts["sex"] = (
        demo.get("sex", pd.Series("", index=demo.index)).fillna("").str.upper().str[:1]
    )

    age = pd.to_numeric(demo.get("age"), errors="coerce")
    age_cod = demo.get("age_cod", pd.Series("YR", index=demo.index)).fillna("YR").str.upper()
    age_years = age.where(age_cod != "DEC", age * 10)
    age_years = age_years.where(age_cod != "MON", age / 12)
    age_years = age_years.where(age_cod != "DY", age / 365)
    parts["age_decade"] = (age_years // 10).fillna(-1).astype(int).astype(str)

    parts["event_ym"] = (
        demo.get("event_dt", pd.Series("", index=demo.index)).fillna("").astype(str).str[:6]
    )
    parts["country"] = (
        demo.get("reporter_country", pd.Series("", index=demo.index)).fillna("").str.upper().str[:2]
    )

    def _sorted_set(table: pd.DataFrame | None, col: str) -> pd.Series:
        if table is None or table.empty or col not in table.columns:
            return pd.Series("", index=demo.index)
        agg = (
            table.dropna(subset=[col])
            .assign(_v=lambda t: t[col].str.upper())
            .groupby("primaryid")["_v"]
            .apply(lambda s: "|".join(sorted(set(s))))
        )
        return demo["primaryid"].map(agg).fillna("")

    # Suspect drugs only: concomitant medication lists vary wildly between
    # reporters describing the same event, suspect drugs rarely do.
    if drug is not None and "role_cod" in drug.columns:
        drug = drug[drug["role_cod"].isin(["PS", "SS"])]
    parts["drugs"] = _sorted_set(drug, "drugname")
    parts["reacs"] = _sorted_set(reac, "pt")

    return parts


def build_case_fingerprints(
    demo: pd.DataFrame,
    drug: pd.DataFrame | None = None,
    reac: pd.DataFrame | None = None,
) -> pd.Series:
    """Hash the fingerprint fields into one MD5 per report."""
    parts = _fingerprint_parts(demo, drug, reac)
    key = parts.astype(str).agg("|".join, axis=1)
    return key.map(lambda s: hashlib.md5(s.encode()).hexdigest())


def deduplicate_probabilistic(
    demo: pd.DataFrame,
    drug: pd.DataFrame | None = None,
    reac: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Remove probable true duplicates across different caseids.

    Reports with identical content fingerprints are collapsed to the
    earliest submission (lowest FDA receipt date, then lowest primaryid).
    Reports with no drug and no reaction content are never merged: an
    empty clinical fingerprint is missing data, not evidence of duplication.
    """
    if demo.empty:
        return demo

    before = len(demo)
    demo = demo.copy()

    parts = _fingerprint_parts(demo, drug, reac)
    key = parts.astype(str).agg("|".join, axis=1)
    demo["_fp"] = key.map(lambda s: hashlib.md5(s.encode()).hexdigest())
    has_content = (parts["drugs"] != "") | (parts["reacs"] != "")

    demo["_fda"] = pd.to_numeric(demo.get("fda_dt"), errors="coerce").fillna(9e13)
    demo["_pid"] = pd.to_numeric(demo.get("primaryid"), errors="coerce").fillna(9e13)

    dupes = (
        demo[has_content]
        .sort_values(["_fp", "_fda", "_pid"])
        .duplicated(subset="_fp", keep="first")
    )
    keep_mask = pd.Series(True, index=demo.index)
    keep_mask.loc[dupes[dupes].index] = False

    deduped = demo[keep_mask].drop(columns=["_fp", "_fda", "_pid"]).reset_index(drop=True)

    removed = before - len(deduped)
    if removed:
        logger.info(
            f"Probabilistic dedup: {before:,} -> {len(deduped):,} reports "
            f"({removed:,} probable cross-caseid duplicates removed)"
        )
    return deduped


def run_deduplication(
    demo: pd.DataFrame,
    drug: pd.DataFrame | None = None,
    reac: pd.DataFrame | None = None,
    probabilistic: bool = True,
) -> pd.DataFrame:
    """Run the full deduplication pipeline.

    Step 1: version dedup (latest caseversion per caseid).
    Step 2: probabilistic dedup across caseids (optional; requires the
            drug and reac tables for a content-aware fingerprint).
    """
    result = deduplicate_by_version(demo)
    if probabilistic:
        result = deduplicate_probabilistic(result, drug=drug, reac=reac)
    return result

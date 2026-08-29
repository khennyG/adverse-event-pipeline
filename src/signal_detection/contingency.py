"""Build 2x2 contingency tables from a FAERS-style report database.

This module takes a DataFrame of standardized drug-event reports and constructs
the 2x2 contingency tables needed by the frequentist and Bayesian signal
detection methods. It operates on a "flat" table where each row represents
a single drug-event pair observation within a deduplicated case.

The core function build_all_tables() returns a dictionary keyed by (drug, event)
tuples, each mapping to a ContingencyTable. For large databases this is the
computational bottleneck, so vectorized pandas/numpy operations are used
throughout.
"""

from __future__ import annotations

import pandas as pd

from .frequentist import ContingencyTable


def build_contingency_table(
    reports: pd.DataFrame,
    drug_col: str,
    event_col: str,
    target_drug: str,
    target_event: str,
    case_col: str = "case_id",
) -> ContingencyTable:
    """Build a single 2x2 table for one drug-event pair.

    Parameters
    ----------
    reports : DataFrame with at least case_col, drug_col, event_col
    drug_col : column containing standardized drug names
    event_col : column containing standardized event (PT) terms
    target_drug : the drug of interest
    target_event : the adverse event of interest
    case_col : column identifying unique cases/reports

    Returns
    -------
    ContingencyTable with counts a, b, c, d
    """
    cases = reports[case_col].unique()
    total_cases = len(cases)

    # Cases with the target drug
    drug_cases = set(reports.loc[reports[drug_col] == target_drug, case_col].unique())

    # Cases with the target event
    event_cases = set(reports.loc[reports[event_col] == target_event, case_col].unique())

    a = len(drug_cases & event_cases)
    b = len(drug_cases - event_cases)
    c = len(event_cases - drug_cases)
    d = total_cases - a - b - c

    return ContingencyTable(a=a, b=b, c=c, d=max(d, 0))


def build_all_tables(
    reports: pd.DataFrame,
    drug_col: str = "drug_name",
    event_col: str = "pt_name",
    case_col: str = "case_id",
    min_count: int = 1,
) -> dict[tuple[str, str], ContingencyTable]:
    """Build contingency tables for all drug-event pairs in the database.

    Uses vectorized set operations for performance on large databases.

    Parameters
    ----------
    reports : DataFrame of standardized drug-event records
    drug_col : column with drug names
    event_col : column with MedDRA Preferred Terms
    case_col : column with deduplicated case identifiers
    min_count : minimum co-occurrence count (a) to include a pair

    Returns
    -------
    dict mapping (drug, event) -> ContingencyTable
    """
    total_cases = reports[case_col].nunique()

    # Pre-compute case sets per drug and per event
    drug_case_sets: dict[str, set] = (
        reports.groupby(drug_col)[case_col]
        .apply(set)
        .to_dict()
    )
    event_case_sets: dict[str, set] = (
        reports.groupby(event_col)[case_col]
        .apply(set)
        .to_dict()
    )

    # Find all co-occurring drug-event pairs with counts
    pair_counts = (
        reports.groupby([drug_col, event_col])[case_col]
        .nunique()
        .reset_index(name="pair_count")
    )
    pair_counts = pair_counts[pair_counts["pair_count"] >= min_count]

    tables: dict[tuple[str, str], ContingencyTable] = {}

    for _, row in pair_counts.iterrows():
        drug = row[drug_col]
        event = row[event_col]
        drug_cases = drug_case_sets[drug]
        event_cases = event_case_sets[event]

        a = row["pair_count"]
        b = len(drug_cases) - a
        c = len(event_cases) - a
        d = total_cases - a - b - c

        tables[(drug, event)] = ContingencyTable(
            a=int(a), b=int(b), c=int(c), d=int(max(d, 0))
        )

    return tables


def expected_counts(
    reports: pd.DataFrame,
    drug_col: str = "drug_name",
    event_col: str = "pt_name",
    case_col: str = "case_id",
) -> pd.DataFrame:
    """Compute expected counts under independence for all drug-event pairs.

    E(drug, event) = N_drug * N_event / N_total

    Used as input to MGPS hyperparameter fitting.

    Returns
    -------
    DataFrame with columns: drug, event, observed, expected
    """
    total = reports[case_col].nunique()

    drug_counts = (
        reports.groupby(drug_col)[case_col]
        .nunique()
        .rename("n_drug")
    )
    event_counts = (
        reports.groupby(event_col)[case_col]
        .nunique()
        .rename("n_event")
    )

    pairs = (
        reports.groupby([drug_col, event_col])[case_col]
        .nunique()
        .reset_index(name="observed")
    )

    pairs = pairs.merge(drug_counts, left_on=drug_col, right_index=True)
    pairs = pairs.merge(event_counts, left_on=event_col, right_index=True)
    pairs["expected"] = pairs["n_drug"] * pairs["n_event"] / total

    return pairs[[drug_col, event_col, "observed", "expected"]].rename(
        columns={drug_col: "drug", event_col: "event"}
    )

"""Pydantic response models for the FAERS Signal Detection API.

Response models are built from the tidy signals frame (one row per pair,
all methods as columns), so a single SignalRecord carries every method's
score and flag together; clients never join across method-specific rows.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class SignalMethod(str, Enum):
    """Method filter values. ANY = flagged by at least one method,
    ALL = flagged by all four."""

    PRR = "PRR"
    ROR = "ROR"
    BCPNN = "BCPNN"
    MGPS = "MGPS"
    ANY = "ANY"
    ALL = "ALL"


class ContingencyCells(BaseModel):
    """2x2 contingency table for one drug-event pair."""

    a: int = Field(description="cases with drug and event")
    b: int = Field(description="cases with drug, without event")
    c: int = Field(description="cases with event, without drug")
    d: int = Field(description="cases with neither")
    n: int = Field(description="total cases")
    expected: float = Field(description="expected a under independence")


class SignalRecord(BaseModel):
    """All method scores for one drug-event pair."""

    drug: str
    event: str
    soc_name: str | None = None
    n_reports: int
    contingency: ContingencyCells

    prr: float | None = None
    prr_lower: float | None = None
    prr_upper: float | None = None
    chi2: float | None = None
    p_value: float | None = None
    p_adjusted: float | None = None

    ror: float | None = None
    ror_lower: float | None = None
    ror_upper: float | None = None

    ic: float | None = None
    ic025: float | None = None
    ic975: float | None = None

    ebgm: float | None = None
    eb05: float | None = None
    eb95: float | None = None

    signal_prr: bool
    signal_ror: bool
    signal_ic: bool
    signal_ebgm: bool
    n_methods_signal: int
    fdr_significant: bool


class SignalListResponse(BaseModel):
    signals: list[SignalRecord]
    total: int
    page: int
    page_size: int


class DrugProfileResponse(BaseModel):
    drug: str
    pairs_scored: int
    total_reports: int
    signal_count: int
    signals_all_methods: int
    top_signals: list[SignalRecord]
    soc_breakdown: dict[str, int]


class CaseRecord(BaseModel):
    """One deduplicated case for drill-down views."""

    caseid: str
    quarter: str
    age_years: float | None = None
    sex: str | None = None
    reporter_country: str | None = None
    event_dt: str | None = None
    serious_outcome: str | None = None
    all_suspect_drugs: list[str]
    all_reactions: list[str]


class CaseListResponse(BaseModel):
    drug: str
    event: str
    cases: list[CaseRecord]
    total_returned: int


class StatsResponse(BaseModel):
    """Database-wide statistics from the last pipeline run."""

    quarters: list[str]
    cases: int
    ingredients: int
    preferred_terms: int
    pairs_scored: int
    signals_prr: int
    signals_ror: int
    signals_ic: int
    signals_ebgm: int
    signals_all_methods: int
    fdr_significant: int


class HealthResponse(BaseModel):
    status: str
    results_loaded: bool
    pairs_available: int
    version: str
    timestamp: datetime

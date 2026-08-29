"""Case-level drill-down endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..data import store
from ..models import CaseListResponse
from ..serializers import to_case_record

router = APIRouter(prefix="/api/v1", tags=["cases"])


@router.get("/cases/{drug}/{event}", response_model=CaseListResponse)
def cases_for_pair(
    drug: str,
    event: str,
    limit: int = Query(100, ge=1, le=1000),
):
    """Deduplicated case reports behind a drug-event pair.

    Served straight off the flat Parquet tables through DuckDB, so this
    works even for pairs below the signal-scoring threshold.
    """
    if not store.ready:
        raise HTTPException(503, "No pipeline results loaded; run the pipeline first")
    df = store.cases(drug, event, limit=limit)
    return CaseListResponse(
        drug=drug.upper(),
        event=event.upper(),
        cases=[to_case_record(r) for _, r in df.iterrows()],
        total_returned=len(df),
    )

"""Signal query endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..data import store
from ..models import SignalListResponse, SignalMethod, SignalRecord
from ..serializers import to_signal_record

router = APIRouter(prefix="/api/v1", tags=["signals"])


@router.get("/signals", response_model=SignalListResponse)
def list_signals(
    drug: str | None = Query(None, description="Substring filter on ingredient"),
    event: str | None = Query(None, description="Substring filter on MedDRA PT"),
    soc: str | None = Query(None, description="Substring filter on system organ class"),
    method: SignalMethod = Query(SignalMethod.ANY),
    min_reports: int = Query(3, ge=1),
    signals_only: bool = Query(True),
    sort_by: str = Query("ebgm", description="Any numeric result column"),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
):
    """Query scored drug-event pairs with filters and pagination."""
    if not store.ready:
        raise HTTPException(503, "No pipeline results loaded; run the pipeline first")
    rows, total = store.query_signals(
        drug=drug, event=event, soc=soc, method=method.value,
        min_reports=min_reports, signals_only=signals_only,
        sort_by=sort_by, page=page, page_size=page_size,
    )
    return SignalListResponse(
        signals=[to_signal_record(r) for _, r in rows.iterrows()],
        total=total, page=page, page_size=page_size,
    )


@router.get("/signals/{drug}/{event}", response_model=SignalRecord)
def signal_detail(drug: str, event: str):
    """Every method's score and the 2x2 table for one drug-event pair."""
    if not store.ready:
        raise HTTPException(503, "No pipeline results loaded; run the pipeline first")
    row = store.pair(drug, event)
    if row is None:
        raise HTTPException(404, f"No scored pair for {drug.upper()} / {event.upper()}")
    return to_signal_record(row)

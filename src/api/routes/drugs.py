"""Drug profile endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..data import store
from ..models import DrugProfileResponse
from ..serializers import to_signal_record

router = APIRouter(prefix="/api/v1", tags=["drugs"])


@router.get("/drugs/{drug}/profile", response_model=DrugProfileResponse)
def drug_profile(drug: str):
    """Signal landscape for one ingredient: totals, top signals, SOC mix."""
    if not store.ready:
        raise HTTPException(503, "No pipeline results loaded; run the pipeline first")
    profile = store.drug_profile(drug)
    if profile is None:
        raise HTTPException(404, f"No scored pairs for {drug.upper()}")
    top = profile.pop("top_signals")
    return DrugProfileResponse(
        **profile,
        top_signals=[to_signal_record(r) for _, r in top.iterrows()],
    )

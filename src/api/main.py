"""FastAPI application for the FAERS Signal Detection API.

Serves the results of the signal detection pipeline:

  GET /health                       - liveness + whether results are loaded
  GET /api/v1/stats                 - database-wide statistics
  GET /api/v1/signals               - filterable, paginated signal query
  GET /api/v1/signals/{drug}/{event} - full method breakdown for one pair
  GET /api/v1/drugs/{drug}/profile  - drug signal profile
  GET /api/v1/cases/{drug}/{event}  - case-level drill-down

Signal results load into memory once at startup (they are small); case
drill-down queries stream from Parquet through DuckDB per request.
Rate limiting is applied per client IP with slowapi when it is installed,
because disproportionality endpoints invite scraping; without slowapi the
API still runs (development convenience, documented in the README).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .data import store
from .models import HealthResponse, StatsResponse
from .routes import cases, drugs, signals

API_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.load()
    yield


app = FastAPI(
    title="FAERS Signal Detection API",
    description=(
        "Pharmacovigilance signal detection over FDA Adverse Event Reporting "
        "System data. Disproportionality methods: PRR, ROR, BCPNN (IC), and "
        "MGPS (EBGM), with Benjamini-Hochberg FDR control and age/sex "
        "stratified confounding screens."
    ),
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

# Optional per-IP rate limiting
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    from slowapi.middleware import SlowAPIMiddleware
    from slowapi.util import get_remote_address

    limiter = Limiter(key_func=get_remote_address, default_limits=["120/minute"])
    app.state.limiter = limiter
    # slowapi's handler is typed narrower than Starlette's protocol expects
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
    app.add_middleware(SlowAPIMiddleware)
except ImportError:  # pragma: no cover
    pass

app.include_router(signals.router)
app.include_router(drugs.router)
app.include_router(cases.router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        raise exc
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy",
        results_loaded=store.ready,
        pairs_available=len(store.signals),
        version=API_VERSION,
        timestamp=datetime.now(timezone.utc),
    )


@app.get("/api/v1/stats", response_model=StatsResponse)
def stats():
    """Statistics from the last pipeline run."""
    if not store.summary:
        raise HTTPException(503, "No pipeline results loaded; run the pipeline first")
    return StatsResponse(**{k: v for k, v in store.summary.items() if k != "confounded_in_top"})

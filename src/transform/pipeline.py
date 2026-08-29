"""Transform orchestration: raw FAERS quarter -> analysis-ready flat table.

For each quarter this runs, in order:

  1. Parse       - DEMO/DRUG/REAC/OUTC from the quarterly ZIP
  2. Stage       - raw tables to Parquet (and DuckDB views)
  3. Deduplicate - latest caseversion per caseid, then probabilistic
                   cross-caseid dedup on a content fingerprint
  4. Normalize   - drug names to RxNorm ingredients (prod_ai first,
                   API within budget, fuzzy fallback)
  5. Code        - reaction PTs against the MedDRA seed for SOC rollup
  6. Flatten     - one row per (case, ingredient, PT), written to
                   data/processed/flat/<quarter>.parquet

Cross-quarter deduplication happens later, at analysis time: a case that
receives a follow-up in a newer quarter appears in both quarterly files,
so `load_flat` keeps only the newest version of each caseid across every
loaded quarter before any counting.

Suspect drugs only: contingency tables count PS (primary suspect) and SS
(secondary suspect) roles. Including concomitant medications is a known
way to drown real signals in background noise (every co-prescribed statin
would accrue every event of the drugs it travels with).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
from loguru import logger

from ..extract.faers_parser import CORE_TABLES, FAERSParser
from ..extract.stager import Stager
from .deduplicator import run_deduplication
from .drug_normalizer import DrugNormalizer
from .meddra_coder import MedDRACoder

SUSPECT_ROLES = ("PS", "SS")

FLAT_COLUMNS = [
    "caseid", "primaryid", "quarter", "ingredient", "match_source", "role_cod",
    "pt", "soc_name", "age_years", "sex", "reporter_country", "event_dt", "serious_outcome",
]


@dataclass
class TransformStats:
    """Per-quarter counts recorded for the quality gates and README."""

    quarter: str
    raw_reports: int = 0
    deduplicated_reports: int = 0
    drug_rows: int = 0
    suspect_drug_rows: int = 0
    unique_drug_names: int = 0
    normalized_mention_rate: float = 0.0
    coverage_by_source: list[dict] = field(default_factory=list)
    unique_pts: int = 0
    soc_coded_mention_rate: float = 0.0
    flat_rows: int = 0


def transform_quarter(
    quarter: str,
    data_dir: Path,
    processed_dir: Path,
    api_budget: int = 2000,
    cache_path: Path | None = None,
    probabilistic_dedup: bool = True,
) -> TransformStats:
    """Run the full transform for one quarter and write the flat table."""
    stats = TransformStats(quarter=quarter.upper())

    parser = FAERSParser(data_dir=data_dir)
    tables = parser.parse_quarter(quarter, tables=CORE_TABLES)
    demo, drug, reac, outc = (tables[t.lower()] for t in CORE_TABLES)
    if demo.empty or drug.empty or reac.empty:
        raise ValueError(f"{quarter}: missing core tables, cannot transform")
    stats.raw_reports = len(demo)

    stager = Stager(processed_dir=processed_dir)
    stager.stage_quarter(quarter, tables)

    # --- Deduplication ------------------------------------------------
    demo = run_deduplication(demo, drug=drug, reac=reac, probabilistic=probabilistic_dedup)
    stats.deduplicated_reports = len(demo)
    kept_ids = set(demo["primaryid"])
    drug = drug[drug["primaryid"].isin(kept_ids)]
    reac = reac[reac["primaryid"].isin(kept_ids)]

    # --- Drug normalization (suspect drugs only) ----------------------
    stats.drug_rows = len(drug)
    if "role_cod" in drug.columns:
        drug = drug[drug["role_cod"].isin(SUSPECT_ROLES)]
    stats.suspect_drug_rows = len(drug)
    stats.unique_drug_names = int(drug["drugname"].nunique())

    cache = cache_path or (processed_dir / "rxnorm_cache.json")
    with DrugNormalizer(cache_path=cache) as normalizer:
        drug, coverage = normalizer.normalize_frame(drug, api_budget=api_budget)
    resolved = coverage[coverage["source"].isin(["prod_ai", "cache", "exact", "approximate", "fuzzy"])]
    stats.normalized_mention_rate = float(resolved["mention_share"].sum())
    stats.coverage_by_source = coverage.to_dict("records")

    # --- MedDRA SOC coding --------------------------------------------
    coder = MedDRACoder.from_seed()
    stats.unique_pts = int(reac["pt"].nunique())
    pt_matches = coder.code_batch(reac["pt"].dropna().unique().tolist())
    soc_map = {pt: m.soc_name for pt, m in pt_matches.items()}
    reac = reac.copy()
    reac["soc_name"] = reac["pt"].map(soc_map)
    stats.soc_coded_mention_rate = float(reac["soc_name"].notna().mean())

    # --- Flatten -------------------------------------------------------
    flat = _build_flat(demo, drug, reac, outc, quarter.upper())
    stats.flat_rows = len(flat)

    flat_dir = processed_dir / "flat"
    flat_dir.mkdir(parents=True, exist_ok=True)
    out = flat_dir / f"{quarter.upper()}.parquet"
    flat.to_parquet(out, index=False)
    logger.info(f"{quarter}: flat table {len(flat):,} rows -> {out}")

    stats_dir = processed_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / f"{quarter.upper()}.json").write_text(json.dumps(asdict(stats), indent=2))

    stager.register_views()
    return stats


def _build_flat(
    demo: pd.DataFrame,
    drug: pd.DataFrame,
    reac: pd.DataFrame,
    outc: pd.DataFrame,
    quarter: str,
) -> pd.DataFrame:
    """Join deduplicated demo, normalized drugs, and coded reactions."""
    age = pd.to_numeric(demo.get("age"), errors="coerce")
    age_cod = demo.get("age_cod", pd.Series("YR", index=demo.index)).fillna("YR").str.upper()
    age_years = age.where(age_cod != "DEC", age * 10)
    age_years = age_years.where(age_cod != "MON", age / 12)
    age_years = age_years.where(age_cod != "DY", age / 365)
    # Implausible ages are reporting errors, not centenarian cohorts
    demo = demo.assign(age_years=age_years.where((age_years >= 0) & (age_years <= 120)))

    demo_cols = [
        c for c in ["primaryid", "caseid", "age_years", "sex", "reporter_country", "event_dt"]
        if c in demo.columns
    ]

    drug_cols = [c for c in ["primaryid", "ingredient", "match_source", "role_cod"] if c in drug.columns]
    reac_cols = [c for c in ["primaryid", "pt", "soc_name"] if c in reac.columns]

    flat = (
        drug[drug_cols]
        .drop_duplicates()
        .merge(reac[reac_cols].drop_duplicates(), on="primaryid", how="inner")
        .merge(demo[demo_cols], on="primaryid", how="inner")
    )
    flat["pt"] = flat["pt"].str.upper().str.strip()
    flat["quarter"] = quarter

    # Most serious outcome per report, in severity order
    if not outc.empty and "outc_cod" in outc.columns:
        severity = {"DE": 0, "LT": 1, "HO": 2, "DS": 3, "CA": 4, "RI": 5, "OT": 6}
        worst = (
            outc.assign(_rank=outc["outc_cod"].map(severity).fillna(9))
            .sort_values("_rank")
            .drop_duplicates("primaryid")
            .set_index("primaryid")["outc_cod"]
        )
        flat["serious_outcome"] = flat["primaryid"].map(worst)
    else:
        flat["serious_outcome"] = None

    return flat[[c for c in FLAT_COLUMNS if c in flat.columns]]


def load_flat(processed_dir: Path, quarters: list[str] | None = None) -> pd.DataFrame:
    """Load flat quarterly tables with cross-quarter case deduplication.

    A case updated in a later quarter appears in multiple quarterly files;
    only its newest primaryid survives. primaryid encodes caseid + version,
    so numeric max per caseid selects the latest submission.
    """
    flat_dir = Path(processed_dir) / "flat"
    paths = sorted(flat_dir.glob("*.parquet"))
    if quarters:
        wanted = {q.upper() for q in quarters}
        paths = [p for p in paths if p.stem in wanted]
    if not paths:
        raise FileNotFoundError(f"No flat tables under {flat_dir}")

    flat = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)

    latest = (
        flat.assign(_pid=pd.to_numeric(flat["primaryid"], errors="coerce"))
        .groupby("caseid")["_pid"]
        .max()
    )
    keep = pd.to_numeric(flat["primaryid"], errors="coerce") == flat["caseid"].map(latest)
    dropped = int((~keep).sum())
    if dropped:
        logger.info(f"Cross-quarter dedup: dropped {dropped:,} rows from superseded case versions")
    return flat[keep].reset_index(drop=True)

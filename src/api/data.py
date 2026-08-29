"""Data access layer for the API.

Signal results are a few hundred thousand rows, so they load once into
memory at startup and every list endpoint is a pandas filter. Case-level
drill-down queries hit the flat Parquet tables through DuckDB instead:
the flat data is tens of millions of rows across quarters and only ever
queried by (drug, event), which DuckDB's Parquet reader serves in
milliseconds without holding anything resident.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from loguru import logger

from ..config.settings import settings


class SignalStore:
    """In-memory signal results + DuckDB-backed case drill-down."""

    def __init__(self, results_dir: Path | None = None, processed_dir: Path | None = None):
        self.results_dir = results_dir or settings.results_dir
        self.processed_dir = processed_dir or settings.processed_dir
        self.signals: pd.DataFrame = pd.DataFrame()
        self.summary: dict = {}

    def load(self) -> None:
        signals_path = self.results_dir / "signals.parquet"
        if signals_path.exists():
            self.signals = pd.read_parquet(signals_path)
            logger.info(f"Loaded {len(self.signals):,} scored pairs from {signals_path}")
        else:
            logger.warning(f"No results at {signals_path}; API starts empty")

        summary_path = self.results_dir / "summary.json"
        if summary_path.exists():
            self.summary = json.loads(summary_path.read_text())

    @property
    def ready(self) -> bool:
        return not self.signals.empty

    def query_signals(
        self,
        drug: str | None = None,
        event: str | None = None,
        soc: str | None = None,
        method: str = "ANY",
        min_reports: int = 3,
        signals_only: bool = True,
        sort_by: str = "ebgm",
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[pd.DataFrame, int]:
        """Filter, sort, and paginate; returns (page_rows, total_matches)."""
        df = self.signals
        if drug:
            df = df[df["drug"].str.contains(drug.upper(), regex=False, na=False)]
        if event:
            df = df[df["event"].str.contains(event.upper(), regex=False, na=False)]
        if soc:
            df = df[df["soc_name"].fillna("").str.contains(soc, case=False, regex=False)]
        df = df[df["n_reports"] >= min_reports]

        if signals_only:
            flag_cols = {
                "PRR": "signal_prr", "ROR": "signal_ror",
                "BCPNN": "signal_ic", "MGPS": "signal_ebgm",
            }
            if method == "ALL":
                df = df[df["n_methods_signal"] == 4]
            elif method in flag_cols:
                df = df[df[flag_cols[method]]]
            else:  # ANY
                df = df[df["n_methods_signal"] >= 1]

        if sort_by not in df.columns:
            sort_by = "ebgm"
        df = df.sort_values(sort_by, ascending=False, na_position="last")

        total = len(df)
        start = (page - 1) * page_size
        return df.iloc[start : start + page_size], total

    def pair(self, drug: str, event: str) -> pd.Series | None:
        df = self.signals
        hit = df[(df["drug"] == drug.upper()) & (df["event"] == event.upper())]
        return hit.iloc[0] if not hit.empty else None

    def drug_profile(self, drug: str) -> dict | None:
        df = self.signals[self.signals["drug"] == drug.upper()]
        if df.empty:
            return None
        flagged = df[df["n_methods_signal"] >= 1]
        return {
            "drug": drug.upper(),
            "pairs_scored": len(df),
            "total_reports": int(df["n_reports"].sum()),
            "signal_count": len(flagged),
            "signals_all_methods": int((df["n_methods_signal"] == 4).sum()),
            "top_signals": flagged.nlargest(15, "ebgm"),
            "soc_breakdown": (
                flagged.groupby(flagged["soc_name"].fillna("Uncoded"))
                .size().sort_values(ascending=False).to_dict()
            ),
        }

    def cases(self, drug: str, event: str, limit: int = 100) -> pd.DataFrame:
        """Case-level drill-down straight off the flat Parquet via DuckDB."""
        import duckdb

        flat_glob = str(self.processed_dir / "flat" / "*.parquet")
        con = duckdb.connect()
        try:
            return con.execute(
                """
                with pair_cases as (
                    select distinct caseid
                    from read_parquet(?)
                    where ingredient = ? and pt = ?
                )
                select f.caseid, f.quarter, f.age_years, f.sex,
                       f.reporter_country, f.event_dt, f.serious_outcome,
                       list(distinct f.ingredient) as all_suspect_drugs,
                       list(distinct f.pt) as all_reactions
                from read_parquet(?) f
                join pair_cases using (caseid)
                group by all
                order by f.caseid
                limit ?
                """,
                [flat_glob, drug.upper(), event.upper(), flat_glob, limit],
            ).df()
        finally:
            con.close()


store = SignalStore()

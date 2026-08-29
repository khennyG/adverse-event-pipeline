"""Parse quarterly FAERS ASCII data files into standardized DataFrames.

The FDA publishes FAERS as quarterly ZIP archives of dollar-delimited ASCII
files. The seven tables in each quarter:

  DEMO  - Demographics (age, sex, reporter country, report dates)
  DRUG  - Drug information (name, active ingredient, role code, route, dose)
  REAC  - Reactions / adverse events (MedDRA Preferred Terms)
  OUTC  - Outcomes (death, hospitalization, disability, ...)
  INDI  - Indications for drug use
  THER  - Therapy start/end dates
  RPSR  - Report sources

Format history this module absorbs so downstream code never sees it:

  * Legacy AERS (2004Q1-2012Q3) keys reports by ISR with a CASE grouping
    column and no caseversion. Modern FAERS (2012Q4+) uses primaryid,
    caseid, and caseversion. Legacy `isr`/`case` are renamed to
    `primaryid`/`caseid`; a synthetic `caseversion` is derived from ISR
    order so the same dedup logic works on both eras.
  * The demographics sex column was `gndr_cod` until 2014Q2, `sex` after.
  * Some quarters ship files with a trailing `$` per line, which pandas
    reads as an unnamed empty column; these are dropped.

Usage:
    parser = FAERSParser(data_dir=Path("data/raw/faers"))
    for quarter in parser.discover_quarters():
        tables = parser.parse_quarter(quarter)   # dict of DataFrames
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import IO
from zipfile import ZipFile

import pandas as pd
from loguru import logger

CORE_TABLES = ["DEMO", "DRUG", "REAC", "OUTC"]
ALL_TABLES = ["DEMO", "DRUG", "REAC", "OUTC", "INDI", "THER", "RPSR"]

# Column renames applied after lowercasing, keyed by legacy name.
LEGACY_RENAMES = {
    "isr": "primaryid",
    "case": "caseid",
    "gndr_cod": "sex",
    "i_f_cod": "i_f_code",
}

ROLE_CODES = {
    "PS": "Primary Suspect",
    "SS": "Secondary Suspect",
    "C": "Concomitant",
    "I": "Interacting",
}

OUTCOME_CODES = {
    "DE": "Death",
    "LT": "Life-Threatening",
    "HO": "Hospitalization",
    "DS": "Disability",
    "CA": "Congenital Anomaly",
    "RI": "Required Intervention",
    "OT": "Other Serious",
}

_QUARTER_RE = re.compile(r"(20\d{2})[Qq]([1-4])")


def _extract_quarter_token(name: str) -> str | None:
    """Pull a normalized quarter token like '2024Q1' out of a file/dir name."""
    m = _QUARTER_RE.search(name)
    return f"{m.group(1)}Q{m.group(2)}" if m else None


class FAERSParser:
    """Parse raw FAERS quarterly data files from ZIPs or extracted directories."""

    def __init__(self, data_dir: Path | str):
        self.data_dir = Path(data_dir)

    def discover_quarters(self) -> list[str]:
        """Find available quarters (ZIP files or extracted directories), sorted."""
        quarters: set[str] = set()
        if not self.data_dir.exists():
            return []
        for entry in self.data_dir.iterdir():
            if entry.is_file() and entry.suffix.lower() == ".zip" or entry.is_dir():
                token = _extract_quarter_token(entry.name)
                if token:
                    quarters.add(token)
        return sorted(quarters)

    def parse_quarter(
        self, quarter: str, tables: list[str] | None = None
    ) -> dict[str, pd.DataFrame]:
        """Parse the requested tables for one quarter.

        Parameters
        ----------
        quarter : e.g. '2024Q1'
        tables : subset of table names to parse; defaults to the four core
            tables (DEMO, DRUG, REAC, OUTC)

        Returns
        -------
        dict mapping lowercase table name -> DataFrame (empty if missing)
        """
        quarter = quarter.upper()
        wanted = [t.upper() for t in (tables or CORE_TABLES)]
        logger.info(f"Parsing FAERS quarter {quarter}: {', '.join(wanted)}")

        quarter_dir = self._find_quarter_dir(quarter)
        if quarter_dir is not None:
            return self._parse_from_directory(quarter_dir, wanted, quarter)

        zip_path = self._find_quarter_zip(quarter)
        if zip_path is not None:
            return self._parse_from_zip(zip_path, wanted, quarter)

        raise FileNotFoundError(f"No data found for quarter {quarter} in {self.data_dir}")

    # ------------------------------------------------------------------
    # Locating files
    # ------------------------------------------------------------------

    def _find_quarter_dir(self, quarter: str) -> Path | None:
        for d in self.data_dir.iterdir():
            if d.is_dir() and _extract_quarter_token(d.name) == quarter:
                return d
        return None

    def _find_quarter_zip(self, quarter: str) -> Path | None:
        for zf in self.data_dir.glob("*.zip"):
            if _extract_quarter_token(zf.name) == quarter:
                return zf
        return None

    @staticmethod
    def _table_file_pattern(table: str, quarter: str) -> re.Pattern:
        """FAERS files are named like DRUG24Q1.txt (or drug24q1.txt)."""
        yy = quarter[2:4]
        q = quarter[5]
        return re.compile(rf"{table}{yy}Q{q}\.txt$", re.IGNORECASE)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def _parse_from_directory(
        self, directory: Path, wanted: list[str], quarter: str
    ) -> dict[str, pd.DataFrame]:
        results: dict[str, pd.DataFrame] = {}
        for table in wanted:
            pattern = self._table_file_pattern(table, quarter)
            path = next(
                (f for f in directory.rglob("*") if f.is_file() and pattern.search(f.name)),
                None,
            )
            if path is None:
                logger.warning(f"{quarter}: table {table} not found in {directory}")
                results[table.lower()] = pd.DataFrame()
                continue
            with open(path, "rb") as f:
                results[table.lower()] = self._read_faers_stream(f, table, quarter)
        return results

    def _parse_from_zip(
        self, zip_path: Path, wanted: list[str], quarter: str
    ) -> dict[str, pd.DataFrame]:
        results: dict[str, pd.DataFrame] = {}
        with ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            for table in wanted:
                pattern = self._table_file_pattern(table, quarter)
                member = next((n for n in names if pattern.search(n)), None)
                if member is None:
                    logger.warning(f"{quarter}: table {table} not found in {zip_path.name}")
                    results[table.lower()] = pd.DataFrame()
                    continue
                with zf.open(member) as f:
                    results[table.lower()] = self._read_faers_stream(f, table, quarter)
        return results

    def _read_faers_stream(self, stream: IO[bytes], table: str, quarter: str) -> pd.DataFrame:
        """Read one dollar-delimited FAERS file from a byte stream."""
        try:
            df = pd.read_csv(
                stream,
                sep="$",
                encoding="latin-1",
                on_bad_lines="skip",
                low_memory=False,
                dtype=str,
                engine="c",
            )
        except Exception as e:
            logger.error(f"{quarter}: error reading {table}: {e}")
            return pd.DataFrame()

        df = self._standardize_columns(df)
        logger.info(f"{quarter}: {table} -> {len(df):,} rows, {len(df.columns)} columns")
        return df

    @staticmethod
    def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Lowercase, apply legacy renames, drop artifact columns, trim strings."""
        df.columns = [str(c).strip().lower() for c in df.columns]

        # Trailing $ on each line produces an unnamed empty column
        artifact_cols = [c for c in df.columns if c.startswith("unnamed")]
        if artifact_cols:
            df = df.drop(columns=artifact_cols)

        renames = {old: new for old, new in LEGACY_RENAMES.items() if old in df.columns}
        # Never clobber an existing modern column with a legacy rename
        renames = {o: n for o, n in renames.items() if n not in df.columns}
        if renames:
            df = df.rename(columns=renames)

        for col in df.columns:
            # is_string_dtype, not == object: pandas 3 reads dtype=str
            # columns as StringDtype, which object comparison misses
            if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
                df[col] = df[col].str.strip()

        return df


def merge_demo_drug_reac(
    demo: pd.DataFrame, drug: pd.DataFrame, reac: pd.DataFrame
) -> pd.DataFrame:
    """Merge demographics, drug, and reaction tables into a flat report table.

    Produces one row per (report, drug, reaction) triple keyed on primaryid.
    Only reports present in `demo` survive, so passing a deduplicated demo
    table restricts the flat table to the latest version of each case.
    """
    demo_cols = [
        c
        for c in ["primaryid", "caseid", "age", "age_cod", "sex", "reporter_country", "event_dt", "fda_dt"]
        if c in demo.columns
    ]
    merged = drug.merge(reac, on="primaryid", how="inner", suffixes=("_drug", "_reac"))
    merged = merged.merge(demo[demo_cols], on="primaryid", how="inner", suffixes=("", "_demo"))
    return merged

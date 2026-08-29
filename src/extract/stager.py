"""Stage parsed FAERS tables into the analytical store.

The staging layer writes each parsed table to partitioned Parquet
(data/processed/staging/<quarter>/<table>.parquet) and registers every
partition as a view in a DuckDB database. DuckDB reads the Parquet files
in place, so staging N quarters costs one copy of the data and the
downstream SQL (dbt models, contingency marts, ad-hoc analysis) runs
against a single `faers.duckdb` file with zero server infrastructure.

For deployments that want a warehouse, `stage_to_postgres` loads the same
DataFrames into PostgreSQL staging tables over SQLAlchemy; the Docker
Compose stack provisions the schema from sql/schema/.

Why Parquet + DuckDB as the default: FAERS is append-only quarterly batch
data queried analytically. A columnar store queried by an embedded engine
is faster than row-oriented Postgres for every access pattern this
pipeline has, and it keeps the whole pipeline runnable in CI.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

STAGING_TABLES = ["demo", "drug", "reac", "outc", "indi", "ther", "rpsr"]


class Stager:
    """Write parsed FAERS tables to Parquet and register them in DuckDB."""

    def __init__(self, processed_dir: Path | str, db_path: Path | str | None = None):
        self.processed_dir = Path(processed_dir)
        self.staging_dir = self.processed_dir / "staging"
        self.db_path = Path(db_path) if db_path else self.processed_dir / "faers.duckdb"

    def stage_quarter(self, quarter: str, tables: dict[str, pd.DataFrame]) -> dict[str, Path]:
        """Write one quarter's tables to Parquet.

        Adds a `quarter` column to every table so partitions can be unioned
        without losing provenance.
        """
        quarter = quarter.upper()
        out_dir = self.staging_dir / quarter
        out_dir.mkdir(parents=True, exist_ok=True)

        written: dict[str, Path] = {}
        for name, df in tables.items():
            if df.empty:
                logger.warning(f"{quarter}: skipping empty table {name}")
                continue
            df = df.copy()
            df["quarter"] = quarter
            path = out_dir / f"{name}.parquet"
            df.to_parquet(path, index=False)
            written[name] = path
            logger.info(f"{quarter}: staged {name} ({len(df):,} rows) -> {path}")
        return written

    def register_views(self) -> None:
        """(Re)create DuckDB views that union all staged quarters per table.

        Each view reads the Parquet partitions directly, so re-registering
        after staging a new quarter is instant.
        """
        import duckdb

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(self.db_path))
        try:
            for table in STAGING_TABLES:
                partitions = sorted(self.staging_dir.glob(f"*/{table}.parquet"))
                if not partitions:
                    continue
                # Absolute path: the views must resolve regardless of the
                # working directory of whoever opens the database (dbt runs
                # from dbt/, the API from the repo root).
                glob_pattern = str(self.staging_dir.resolve() / "*" / f"{table}.parquet")
                con.execute(
                    f"create or replace view raw_{table} as "
                    f"select * from read_parquet('{glob_pattern}', union_by_name=true)"
                )
                row = con.execute(f"select count(*) from raw_{table}").fetchone()
                n = row[0] if row else 0
                logger.info(f"view raw_{table}: {len(partitions)} partition(s), {n:,} rows")
        finally:
            con.close()

    def staged_quarters(self) -> list[str]:
        """Quarters that have at least one staged table."""
        if not self.staging_dir.exists():
            return []
        return sorted(d.name for d in self.staging_dir.iterdir() if d.is_dir() and any(d.glob("*.parquet")))


def stage_to_postgres(
    tables: dict[str, pd.DataFrame],
    quarter: str,
    database_url: str,
    schema: str = "staging",
    chunksize: int = 50_000,
) -> None:
    """Load parsed FAERS tables into PostgreSQL staging tables.

    Appends with a `quarter` column; the DDL in sql/schema/ defines the
    target tables. Used by the Docker Compose deployment path.
    """
    from sqlalchemy import create_engine

    engine = create_engine(database_url)
    for name, df in tables.items():
        if df.empty:
            continue
        df = df.copy()
        df["quarter"] = quarter.upper()
        df.to_sql(name, engine, schema=schema, if_exists="append", index=False, chunksize=chunksize)
        logger.info(f"{quarter}: loaded {len(df):,} rows into {schema}.{name}")

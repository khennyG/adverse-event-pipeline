"""Centralized configuration for the FAERS pipeline.

All values can be overridden by environment variables or a .env file
(POSTGRES_HOST=..., FAERS_DATA_DIR=..., etc.). Signal detection thresholds
live here so the published decision rules are configuration, not magic
numbers scattered through the code.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # PostgreSQL (Docker Compose deployment path)
    postgres_user: str = "faers"
    postgres_password: str = "faers_dev"
    postgres_db: str = "faers_signals"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    # RxNorm / RxNav
    rxnorm_base_url: str = "https://rxnav.nlm.nih.gov/REST"
    rxnorm_api_budget: int = 2000

    # Paths
    project_root: Path = Path(__file__).resolve().parents[2]
    faers_data_dir: Path = Path("data/raw/faers")
    processed_dir: Path = Path("data/processed")
    results_dir: Path = Path("results")

    log_level: str = "INFO"

    # Signal detection thresholds (published decision rules)
    min_report_count: int = 3
    prr_threshold: float = 2.0
    prr_chi2_threshold: float = 4.0
    ror_lower_ci_threshold: float = 1.0
    ic025_threshold: float = 0.0
    ebgm_threshold: float = 2.0
    eb05_threshold: float = 1.0
    fdr_alpha: float = 0.05

    @property
    def database_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()

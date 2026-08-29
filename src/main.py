"""CLI entrypoint for the FAERS adverse event signal detection pipeline.

Commands mirror the pipeline stages:

    python -m src.main download  --start 2024Q1 --end 2024Q4
    python -m src.main transform --quarter 2024Q1 [--api-budget 2000]
    python -m src.main detect    [--min-reports 3]
    python -m src.main run       --start 2024Q1 --end 2024Q4   # everything

`detect` reads every transformed quarter, deduplicates cases across
quarters, scores all drug-event pairs with PRR/ROR/BCPNN/MGPS, applies
FDR correction, runs the age/sex confounding screen, checks the positive
control gate, and writes the results/ directory the API, dashboard, and
notebooks read.
"""

from __future__ import annotations

import json
import sys

import click
from loguru import logger

from .config.settings import settings

logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
    level=settings.log_level,
)


@click.group()
def cli():
    """FAERS adverse event signal detection pipeline."""


@cli.command()
@click.option("--quarters", "-q", multiple=True)
@click.option("--start", default=None)
@click.option("--end", default=None)
def download(quarters: tuple[str, ...], start: str | None, end: str | None):
    """Download FAERS quarterly extracts from the FDA archive."""
    from scripts.download_faers import download_quarter, quarter_range

    wanted = quarter_range(start, end) if start and end else [q.upper() for q in quarters]
    if not wanted:
        raise click.UsageError("Specify --quarters or --start/--end")
    failed = [q for q in wanted if download_quarter(q, settings.faers_data_dir) is None]
    if failed:
        raise click.ClickException(f"Failed downloads: {failed}")


@cli.command()
@click.option("--quarter", required=True, help="FAERS quarter, e.g. 2024Q1")
@click.option("--api-budget", default=2000, type=int, help="Max RxNorm API lookups")
@click.option("--skip-probabilistic-dedup", is_flag=True)
def transform(quarter: str, api_budget: int, skip_probabilistic_dedup: bool):
    """Parse, stage, deduplicate, normalize, and flatten one quarter."""
    from .extract.faers_parser import CORE_TABLES, FAERSParser
    from .transform.pipeline import transform_quarter
    from .validation.gates import post_extract_gate, post_transform_gate

    report_dir = settings.results_dir

    parser = FAERSParser(data_dir=settings.faers_data_dir)
    tables = parser.parse_quarter(quarter, tables=CORE_TABLES)
    post_extract_gate(tables, quarter.upper(), report_dir=report_dir)

    stats = transform_quarter(
        quarter,
        data_dir=settings.faers_data_dir,
        processed_dir=settings.processed_dir,
        api_budget=api_budget,
        probabilistic_dedup=not skip_probabilistic_dedup,
    )
    from dataclasses import asdict

    post_transform_gate(asdict(stats), report_dir=report_dir)
    logger.info(f"{quarter}: transform complete ({stats.flat_rows:,} flat rows)")


@cli.command()
@click.option("--min-reports", default=3, type=int, help="Minimum a-cell count per pair")
@click.option("--confound-top-n", default=100, type=int, help="Signals screened for confounding")
def detect(min_reports: int, confound_top_n: int):
    """Score all drug-event pairs and write the results directory."""
    import pandas as pd

    from .signal_detection.runner import build_pair_counts, run_all_methods
    from .signal_detection.stratification import confounding_screen
    from .transform.pipeline import load_flat
    from .validation.gates import POSITIVE_CONTROLS, post_signal_gate

    results_dir = settings.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    flat = load_flat(settings.processed_dir)
    logger.info(
        f"Analysis set: {flat['caseid'].nunique():,} cases, "
        f"{flat['ingredient'].nunique():,} ingredients, {flat['pt'].nunique():,} PTs"
    )

    # The MGPS prior is fitted on every pair with at least one co-report
    # (truncation-corrected at 1); only pairs with >= min_reports are scored.
    fit_counts = build_pair_counts(flat, min_count=1)
    counts = build_pair_counts(flat, min_count=min_reports)
    signals = run_all_methods(counts, min_count=min_reports, fit_counts=fit_counts)

    # Attach the dominant SOC per event for downstream color/grouping
    soc = flat.dropna(subset=["soc_name"]).groupby("pt")["soc_name"].agg(
        lambda s: s.mode().iloc[0]
    )
    signals["soc_name"] = signals["event"].map(soc)

    signals.to_parquet(results_dir / "signals.parquet", index=False)
    signals.nlargest(1000, "ebgm").to_csv(results_dir / "signals_top1000.csv", index=False)

    controls = pd.DataFrame(
        [
            signals[(signals["drug"] == d) & (signals["event"] == e)]
            .assign(control=f"{d} - {e}")
            .iloc[0]
            if not signals[(signals["drug"] == d) & (signals["event"] == e)].empty
            else pd.Series({"control": f"{d} - {e}", "drug": d, "event": e})
            for d, e in POSITIVE_CONTROLS
        ]
    )
    controls.to_csv(results_dir / "positive_controls.csv", index=False)

    confounding = confounding_screen(flat, signals, top_n=confound_top_n)
    confounding.to_csv(results_dir / "confounding_screen.csv", index=False)

    volume = (
        flat.groupby("quarter")["caseid"].nunique().rename("cases").reset_index()
    )
    volume.to_csv(results_dir / "quarterly_volume.csv", index=False)

    summary = {
        "quarters": sorted(flat["quarter"].unique().tolist()),
        "cases": int(flat["caseid"].nunique()),
        "ingredients": int(flat["ingredient"].nunique()),
        "preferred_terms": int(flat["pt"].nunique()),
        "pairs_scored": int(len(signals)),
        "signals_prr": int(signals["signal_prr"].sum()),
        "signals_ror": int(signals["signal_ror"].sum()),
        "signals_ic": int(signals["signal_ic"].sum()),
        "signals_ebgm": int(signals["signal_ebgm"].sum()),
        "signals_all_methods": int((signals["n_methods_signal"] == 4).sum()),
        "fdr_significant": int(signals["fdr_significant"].sum()),
        "confounded_in_top": int(confounding["confounded"].sum()) if not confounding.empty else 0,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"Results written to {results_dir}")

    post_signal_gate(signals, report_dir=results_dir)


@cli.command()
@click.option("--start", required=True)
@click.option("--end", required=True)
@click.option("--api-budget", default=2000, type=int)
def run(start: str, end: str, api_budget: int):
    """Full pipeline: download -> transform every quarter -> detect."""
    from scripts.download_faers import quarter_range

    ctx = click.get_current_context()
    quarters = quarter_range(start, end)
    ctx.invoke(download, quarters=tuple(quarters), start=None, end=None)
    for q in quarters:
        ctx.invoke(transform, quarter=q, api_budget=api_budget, skip_probabilistic_dedup=False)
    ctx.invoke(detect)
    logger.info("Full pipeline run complete")


if __name__ == "__main__":
    cli()

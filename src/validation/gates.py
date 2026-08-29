"""Quality gates between pipeline stages.

Three gates, mirroring the stage boundaries:

  post-extract    - the parsed tables are structurally sound (halt on fail)
  post-transform  - coverage and dedup rates meet targets (warn on fail)
  post-signal     - known positive controls are detected and no impossible
                    values exist (halt on fail)

Each check returns a GateResult; a gate halts by raising GateFailure only
for `severity="halt"` checks. Everything is logged either way, and the full
gate report is written to results/ so a failed CI run says exactly what
broke.

The positive controls are drug-event pairs with decades of regulatory
history behind them. If warfarin-gastrointestinal haemorrhage does not
surface as a signal, the problem is the pipeline, not warfarin; halting on
missed controls catches join bugs, dedup bugs, and normalization
regressions that no schema check would notice.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from loguru import logger

# (ingredient, MedDRA PT) pairs, both uppercase as they appear in the flat
# table. Every pair is an established, labeled adverse reaction.
POSITIVE_CONTROLS: list[tuple[str, str]] = [
    ("WARFARIN", "GASTROINTESTINAL HAEMORRHAGE"),
    ("CLOZAPINE", "AGRANULOCYTOSIS"),
    ("AMIODARONE", "HYPOTHYROIDISM"),
    ("METOCLOPRAMIDE", "TARDIVE DYSKINESIA"),
    ("ATORVASTATIN", "RHABDOMYOLYSIS"),
    ("ALLOPURINOL", "STEVENS-JOHNSON SYNDROME"),
]

MIN_CONTROLS_DETECTED = 4  # of the six; a single-quarter run may lack counts


@dataclass
class GateResult:
    gate: str
    check: str
    passed: bool
    severity: str  # "halt" or "warn"
    detail: str


class GateFailure(RuntimeError):
    """Raised when a halt-severity check fails."""


def _finish(gate: str, results: list[GateResult], report_dir: Path | None) -> list[GateResult]:
    for r in results:
        log = logger.info if r.passed else (logger.error if r.severity == "halt" else logger.warning)
        log(f"[{r.gate}] {'PASS' if r.passed else 'FAIL'} {r.check}: {r.detail}")
    if report_dir:
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / f"gate_{gate}.json"
        existing = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(existing + [asdict(r) for r in results], indent=2))
    hard = [r for r in results if not r.passed and r.severity == "halt"]
    if hard:
        raise GateFailure(f"Gate '{gate}' failed: " + "; ".join(r.check for r in hard))
    return results


def post_extract_gate(
    tables: dict[str, pd.DataFrame], quarter: str, report_dir: Path | None = None
) -> list[GateResult]:
    """Structural checks on freshly parsed tables. Halts the pipeline on failure."""
    g = "post_extract"
    results: list[GateResult] = []

    required_cols = {
        "demo": {"primaryid", "caseid"},
        "drug": {"primaryid", "drugname", "role_cod"},
        "reac": {"primaryid", "pt"},
    }
    # A real FAERS quarter has hundreds of thousands of reports; a tiny
    # table means a truncated download or a parse that silently lost rows.
    min_rows = {"demo": 100_000, "drug": 300_000, "reac": 300_000}

    for name, cols in required_cols.items():
        df = tables.get(name, pd.DataFrame())
        missing = cols - set(df.columns)
        results.append(GateResult(
            g, f"{quarter}/{name}: required columns", not missing, "halt",
            f"missing {sorted(missing)}" if missing else "all present",
        ))
        results.append(GateResult(
            g, f"{quarter}/{name}: row count", len(df) >= min_rows[name], "halt",
            f"{len(df):,} rows (minimum {min_rows[name]:,})",
        ))
        if not df.empty:
            all_null = [c for c in cols & set(df.columns) if df[c].isna().all()]
            results.append(GateResult(
                g, f"{quarter}/{name}: no all-null key columns", not all_null, "halt",
                f"all-null: {all_null}" if all_null else "ok",
            ))

    demo = tables.get("demo", pd.DataFrame())
    if "primaryid" in demo.columns:
        dupes = int(demo["primaryid"].duplicated().sum())
        results.append(GateResult(
            g, f"{quarter}/demo: primaryid uniqueness", dupes == 0, "warn",
            f"{dupes:,} duplicated primaryids" if dupes else "unique",
        ))

    return _finish(g, results, report_dir)


def post_transform_gate(
    stats: dict, report_dir: Path | None = None
) -> list[GateResult]:
    """Coverage and dedup targets. Warns rather than halts: a coverage dip
    degrades precision but does not invalidate the run."""
    g = "post_transform"
    results: list[GateResult] = []
    q = stats["quarter"]

    norm_rate = stats["normalized_mention_rate"]
    results.append(GateResult(
        g, f"{q}: drug normalization coverage >= 85%", norm_rate >= 0.85, "warn",
        f"{norm_rate:.1%} of drug mentions mapped",
    ))

    dedup_rate = 1 - stats["deduplicated_reports"] / max(stats["raw_reports"], 1)
    results.append(GateResult(
        g, f"{q}: dedup rate plausible (0-40%)", 0.0 <= dedup_rate <= 0.40, "halt",
        f"{dedup_rate:.1%} of reports removed as duplicates",
    ))

    soc_rate = stats["soc_coded_mention_rate"]
    results.append(GateResult(
        g, f"{q}: SOC coding coverage >= 60%", soc_rate >= 0.60, "warn",
        f"{soc_rate:.1%} of reaction mentions rolled up to a SOC",
    ))

    results.append(GateResult(
        g, f"{q}: flat table non-empty", stats["flat_rows"] > 0, "halt",
        f"{stats['flat_rows']:,} rows",
    ))
    return _finish(g, results, report_dir)


def post_signal_gate(
    signals: pd.DataFrame, report_dir: Path | None = None
) -> list[GateResult]:
    """Positive controls and value sanity. Halts on failure."""
    g = "post_signal"
    results: list[GateResult] = []

    detected, missed = [], []
    for drug, event in POSITIVE_CONTROLS:
        row = signals[(signals["drug"] == drug) & (signals["event"] == event)]
        if not row.empty and int(row.iloc[0]["n_methods_signal"]) >= 2:
            detected.append(f"{drug}-{event}")
        else:
            missed.append(f"{drug}-{event}")
    results.append(GateResult(
        g, f"positive controls: >= {MIN_CONTROLS_DETECTED}/{len(POSITIVE_CONTROLS)} detected",
        len(detected) >= MIN_CONTROLS_DETECTED, "halt",
        f"detected {len(detected)}: {detected}; missed: {missed or 'none'}",
    ))

    finite = signals[["prr", "ror", "ebgm"]].dropna()
    neg = int((finite < 0).sum().sum())
    results.append(GateResult(
        g, "no negative ratio estimates", neg == 0, "halt", f"{neg} negative values"
    ))

    bad_ci = int((signals["prr_lower"] > signals["prr_upper"]).sum())
    results.append(GateResult(
        g, "confidence interval ordering", bad_ci == 0, "halt",
        f"{bad_ci} pairs with lower > upper",
    ))

    bad_p = int(((signals["p_value"] < 0) | (signals["p_value"] > 1)).sum())
    results.append(GateResult(
        g, "p-values in [0, 1]", bad_p == 0, "halt", f"{bad_p} out-of-range p-values"
    ))

    return _finish(g, results, report_dir)

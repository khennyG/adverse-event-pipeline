"""Render the project's signature figures from pipeline results.

Every figure is built from the shape of the pharmacovigilance problem
rather than poured into a stock chart type:

  shrinkage_comets   - each drug-event pair drawn as a comet from its
                       crude observed/expected ratio to its shrunk EBGM.
                       The geometry IS the Bayesian argument: thin
                       evidence gets dragged to the null, real signals
                       hold their ground.
  signal_spectrum    - IC025 for every pair rendered as spectral lines
                       above a noise floor, banded by system organ class.
                       Pharmacovigilance calls them signals; draw them
                       as signals.
  volcano            - effect size vs FDR-adjusted significance, the
                       required epidemiology view, restyled in-system.
  method_agreement   - which combinations of the four methods flag the
                       same pairs, as direct-labeled tally bars.
  drug_fingerprints  - a Dear Data-style glyph per drug: petals are SOCs,
                       petal length is signal count in that SOC.

Outputs: docs/img/*.png (for the README, dark ground) and
docs/interactive/*.html (self-contained interactive versions).

Usage:
    python scripts/make_figures.py [--results results] [--out docs]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import click
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from loguru import logger
from plotly.subplots import make_subplots

# Allow `python scripts/make_figures.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.gates import POSITIVE_CONTROLS  # noqa: E402
from src.viz.theme import (  # noqa: E402
    DARK_BG,
    DARK_PANEL,
    FONT_MONO,
    INK,
    INK_MUTED,
    NOISE,
    OTHER_SOC,
    SIGNAL_RED,
    SOC_COLORS,
    register_template,
)

PNG_SCALE = 2


def _save(fig: go.Figure, name: str, out: Path, width: int, height: int) -> None:
    img_dir = out / "img"
    html_dir = out / "interactive"
    img_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)
    fig.write_image(img_dir / f"{name}.png", width=width, height=height, scale=PNG_SCALE)
    fig.write_html(html_dir / f"{name}.html", include_plotlyjs="cdn")
    logger.info(f"wrote {name} ({width}x{height})")


# ----------------------------------------------------------------------
# Figure 1: shrinkage comets
# ----------------------------------------------------------------------

def _segments(x: np.ndarray, y0: np.ndarray, y1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Disconnected vertical segments as one NaN-separated polyline."""
    xs = np.column_stack([x, x, np.full(len(x), np.nan)]).ravel()
    ys = np.column_stack([y0, y1, np.full(len(x), np.nan)]).ravel()
    return xs, ys


def shrinkage_comets(signals: pd.DataFrame, out: Path) -> None:
    df = signals.dropna(subset=["expected", "ebgm"]).copy()
    df = df[(df["expected"] > 0) & (df["ebgm"] > 0)]
    df["rr_crude"] = df["n_reports"] / df["expected"]
    df = df[df["rr_crude"] > 0]

    # Legibility on a half-million-pair database: the strongest signals
    # plus a stratified sample of everything else
    flagged = df[df["signal_ebgm"]]
    if len(flagged) > 6000:
        supported = flagged[flagged["expected"] >= 0.5]
        flagged = pd.concat([
            supported.nlargest(3000, "ebgm"),
            flagged.sample(3000, random_state=7),
        ]).drop_duplicates(subset=["drug", "event"])
    quiet = df[~df["signal_ebgm"]]
    quiet = quiet.sample(min(3000, len(quiet)), random_state=7)

    fig = go.Figure()

    def comet_segments(rows: pd.DataFrame, color: str, width: float, opacity: float, name: str):
        xs, ys = _segments(
            rows["expected"].to_numpy(),
            rows["rr_crude"].to_numpy(),
            rows["ebgm"].to_numpy(),
        )
        fig.add_trace(go.Scattergl(
            x=xs, y=ys, mode="lines", name=name,
            line={"color": color, "width": width}, opacity=opacity,
            hoverinfo="skip", showlegend=False,
        ))

    comet_segments(quiet, NOISE, 0.7, 0.5, "background")
    for soc, hue in SOC_COLORS.items():
        rows = flagged[flagged["soc_name"] == soc]
        if len(rows):
            comet_segments(rows, hue, 0.9, 0.55, soc)
    comet_segments(flagged[~flagged["soc_name"].isin(SOC_COLORS)], OTHER_SOC, 0.9, 0.45, "other")

    # Comet heads: the shrunk estimate (what MGPS actually reports)
    fig.add_trace(go.Scattergl(
        x=quiet["expected"], y=quiet["ebgm"], mode="markers",
        marker={"color": NOISE, "size": 3, "opacity": 0.6},
        name="below threshold", hoverinfo="skip",
    ))
    for soc, hue in list(SOC_COLORS.items()) + [("Other SOCs", OTHER_SOC)]:
        rows = flagged[flagged["soc_name"] == soc] if soc in SOC_COLORS else flagged[
            ~flagged["soc_name"].isin(SOC_COLORS)
        ]
        if not len(rows):
            continue
        fig.add_trace(go.Scattergl(
            x=rows["expected"], y=rows["ebgm"], mode="markers",
            marker={"color": hue, "size": 5, "opacity": 0.9,
                    "line": {"color": DARK_BG, "width": 0.5}},
            name=soc.split(" disorders")[0] if soc in SOC_COLORS else soc,
            customdata=np.stack([rows["drug"], rows["event"], rows["rr_crude"],
                                 rows["ebgm"], rows["n_reports"]], axis=1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> - %{customdata[1]}<br>"
                "crude O/E %{customdata[2]:.1f} -> EBGM %{customdata[3]:.1f}"
                "<br>N=%{customdata[4]}<extra></extra>"
            ),
        ))

    # Positive controls: ringed and labeled
    controls = df.merge(
        pd.DataFrame(POSITIVE_CONTROLS, columns=["drug", "event"]), on=["drug", "event"]
    )
    if len(controls):
        fig.add_trace(go.Scatter(
            x=controls["expected"], y=controls["ebgm"], mode="markers",
            marker={"color": "rgba(0,0,0,0)", "size": 13,
                    "line": {"color": SIGNAL_RED, "width": 1.6}},
            name="positive controls", hoverinfo="skip",
        ))
        # Staggered annotations with leader lines; direct text collides
        # in the dense middle of the field
        controls = controls.sort_values("ebgm", ascending=False).reset_index(drop=True)
        for i, r in controls.iterrows():
            fig.add_annotation(
                x=np.log10(r["expected"]), y=np.log10(r["ebgm"]),
                text=f"{r['drug'].title()} - {r['event'].lower()}",
                font={"family": FONT_MONO, "size": 10, "color": INK},
                arrowcolor=SIGNAL_RED, arrowwidth=1, arrowhead=0,
                ax=170, ay=-200 + i * 34,
            )

    fig.add_hline(y=1, line={"color": INK_MUTED, "width": 1, "dash": "dot"})
    fig.add_hline(y=2, line={"color": SIGNAL_RED, "width": 1, "dash": "dash"},
                  annotation_text="EBGM signal threshold",
                  annotation_position="bottom left",
                  annotation_font={"family": FONT_MONO, "size": 11, "color": SIGNAL_RED})

    fig.update_layout(
        title=(
            "WHAT BAYESIAN SHRINKAGE DOES<br>"
            f"<span style='font-size:12px;color:{INK_MUTED}'>each comet is one "
            "drug-event pair falling from its crude observed/expected ratio to its "
            "shrunk EBGM - thin evidence collapses toward 1, real signals hold</span>"
        ),
        xaxis={"type": "log", "title": "expected co-reports under independence (log)"},
        yaxis={"type": "log", "title": "observed / expected (log)"},
        legend={"orientation": "h", "y": -0.14, "itemsizing": "constant"},
        height=680, width=1200,
    )
    _save(fig, "shrinkage_comets", out, 1200, 680)


# ----------------------------------------------------------------------
# Figure 2: signal spectrum
# ----------------------------------------------------------------------

def signal_spectrum(signals: pd.DataFrame, out: Path) -> None:
    df = signals.dropna(subset=["ic025"]).copy()
    df["soc_group"] = df["soc_name"].where(df["soc_name"].isin(SOC_COLORS), "Other SOCs")
    order = list(SOC_COLORS) + ["Other SOCs"]
    df["soc_group"] = pd.Categorical(df["soc_group"], categories=order, ordered=True)
    df = df.sort_values(["soc_group", "ic025"], ascending=[True, True]).reset_index(drop=True)
    df["x"] = np.arange(len(df))

    fig = go.Figure()

    # Noise floor: sub-threshold pairs, downsampled and quiet
    quiet = df[df["ic025"] <= 0]
    quiet = quiet.sample(min(8000, len(quiet)), random_state=7)
    fig.add_trace(go.Scattergl(
        x=quiet["x"], y=quiet["ic025"], mode="markers",
        marker={"color": NOISE, "size": 2, "opacity": 0.45},
        name="noise floor (IC025 <= 0)", hoverinfo="skip",
    ))

    # Signal lines: one spectral line per flagged pair, downsampled per
    # SOC toward the tallest peaks so the print stays legible
    for soc in order:
        rows = df[(df["soc_group"] == soc) & (df["ic025"] > 0)]
        if not len(rows):
            continue
        if len(rows) > 1500:
            rows = pd.concat([
                rows.nlargest(500, "ic025"),
                rows.sample(1000, random_state=7),
            ]).drop_duplicates(subset=["drug", "event"])
        hue = SOC_COLORS.get(soc, OTHER_SOC)
        xs, ys = _segments(
            rows["x"].to_numpy(),
            np.zeros(len(rows)),
            rows["ic025"].to_numpy(),
        )
        fig.add_trace(go.Scattergl(
            x=xs, y=ys, mode="lines", line={"color": hue, "width": 1.1},
            opacity=0.8, name=soc.split(" disorders")[0], hoverinfo="skip",
        ))
        fig.add_trace(go.Scattergl(
            x=rows["x"], y=rows["ic025"], mode="markers",
            marker={"color": hue, "size": 3.5}, showlegend=False,
            customdata=np.stack([rows["drug"], rows["event"], rows["ic025"],
                                 rows["n_reports"]], axis=1),
            hovertemplate=("<b>%{customdata[0]}</b> - %{customdata[1]}<br>"
                           "IC025 %{customdata[2]:.2f} | N=%{customdata[3]}<extra></extra>"),
        ))

    # Label the tallest peaks, collision-avoided by taking per-SOC maxima
    # Label only the four tallest well-supported peaks (expected >= 0.5):
    # the tallest raw peaks are single-cluster artifacts, and a label is
    # an endorsement. Annotations stagger and stay inside the frame.
    peaks = (
        df[(df["ic025"] > 0) & (df["expected"] >= 0.5)]
        .groupby("soc_group", observed=True)
        .apply(lambda g: g.nlargest(1, "ic025"), include_groups=False)
        .reset_index()
        .nlargest(4, "ic025")
        .sort_values("x")
        .reset_index(drop=True)
    )
    x_max = float(df["x"].max())
    for i, r in peaks.iterrows():
        near_right = r["x"] > 0.75 * x_max
        fig.add_annotation(
            x=r["x"], y=r["ic025"],
            text=f"{r['drug'].title()}<br>{r['event'].lower()}",
            font={"family": FONT_MONO, "size": 10, "color": INK},
            arrowcolor=INK_MUTED, arrowwidth=1, arrowhead=0,
            ax=-70 if near_right else 70, ay=-30 - (i % 2) * 34,
            xanchor="right" if near_right else "left",
        )

    fig.add_hline(y=0, line={"color": INK_MUTED, "width": 1})
    fig.update_layout(
        title=(
            "THE SIGNAL SPECTRUM<br>"
            f"<span style='font-size:12px;color:{INK_MUTED}'>every drug-event pair "
            "as a spectral line - height is IC025, the conservative bound of the "
            "Bayesian information component; below zero is background noise</span>"
        ),
        xaxis={"title": "drug-event pairs, banded by system organ class",
               "showticklabels": False, "showgrid": False},
        yaxis={"title": "IC025 (bits)"},
        legend={"orientation": "h", "y": -0.1},
        height=620, width=1400,
    )
    _save(fig, "signal_spectrum", out, 1400, 620)


# ----------------------------------------------------------------------
# Figure 3: volcano
# ----------------------------------------------------------------------

def volcano(signals: pd.DataFrame, out: Path) -> None:
    df = signals.dropna(subset=["prr", "p_adjusted"]).copy()
    df = df[df["prr"] > 0]
    df["log2_prr"] = np.log2(df["prr"])
    # Floor the p-values at the smallest positive float to keep -log10 finite
    # q-values underflow to 0 for the extreme pairs; cap the display at
    # 60 (stated on the axis) instead of stacking a stripe at 300
    df["neg_log_p"] = np.minimum(-np.log10(df["p_adjusted"].clip(lower=1e-300)), 60.0)
    df["soc_group"] = df["soc_name"].where(df["soc_name"].isin(SOC_COLORS), "Other SOCs")

    sig = df[df["fdr_significant"] & (df["prr"] >= 2)]
    if len(sig) > 9000:
        sig = pd.concat([
            sig.nlargest(3000, "neg_log_p"),
            sig.sample(6000, random_state=7),
        ]).drop_duplicates(subset=["drug", "event"])
    rest = df.drop(sig.index, errors="ignore")
    rest = rest.sample(min(6000, len(rest)), random_state=7)

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=rest["log2_prr"], y=rest["neg_log_p"], mode="markers",
        marker={"color": NOISE, "size": 3, "opacity": 0.5},
        name="not significant", hoverinfo="skip",
    ))
    for soc in list(SOC_COLORS) + ["Other SOCs"]:
        rows = sig[sig["soc_group"] == soc]
        if not len(rows):
            continue
        fig.add_trace(go.Scattergl(
            x=rows["log2_prr"], y=rows["neg_log_p"], mode="markers",
            marker={"color": SOC_COLORS.get(soc, OTHER_SOC), "size": 4.5, "opacity": 0.85},
            name=soc.split(" disorders")[0],
            customdata=np.stack([rows["drug"], rows["event"], rows["prr"],
                                 rows["p_adjusted"]], axis=1),
            hovertemplate=("<b>%{customdata[0]}</b> - %{customdata[1]}<br>"
                           "PRR %{customdata[2]:.1f} | q=%{customdata[3]:.2e}<extra></extra>"),
        ))

    # Direct-label the most extreme corners
    supported = sig[sig["expected"] >= 0.5]
    extremes = (
        supported.nlargest(4, "log2_prr")
        .drop_duplicates(subset=["drug"])
        .sort_values("log2_prr")
        .reset_index(drop=True)
    )
    for i, r in extremes.iterrows():
        fig.add_annotation(
            x=r["log2_prr"], y=r["neg_log_p"],
            text=f"{r['drug'].title()} - {r['event'].lower()}",
            font={"family": FONT_MONO, "size": 10, "color": INK},
            arrowcolor=INK_MUTED, arrowwidth=1, arrowhead=0,
            ax=-40, ay=-60 - i * 26, xanchor="right",
        )

    fig.add_vline(x=1, line={"color": SIGNAL_RED, "width": 1, "dash": "dash"},
                  annotation_text="PRR=2",
                  annotation_font={"family": FONT_MONO, "size": 11, "color": SIGNAL_RED})
    fig.add_hline(y=-math.log10(0.05), line={"color": SIGNAL_RED, "width": 1, "dash": "dash"},
                  annotation_text="q=0.05",
                  annotation_font={"family": FONT_MONO, "size": 11, "color": SIGNAL_RED})

    fig.update_layout(
        title=(
            "SIGNAL VOLCANO<br>"
            f"<span style='font-size:12px;color:{INK_MUTED}'>effect size against "
            "FDR-adjusted significance; colored pairs clear both the PRR and the "
            "Benjamini-Hochberg bar</span>"
        ),
        xaxis={"title": "log2(PRR)"},
        yaxis={"title": "-log10(q), capped at 60"},
        legend={"orientation": "h", "y": -0.14},
        height=660, width=1100,
    )
    _save(fig, "volcano", out, 1100, 660)


# ----------------------------------------------------------------------
# Figure 4: method agreement
# ----------------------------------------------------------------------

def method_agreement(signals: pd.DataFrame, out: Path) -> None:
    flags = signals[["signal_prr", "signal_ror", "signal_ic", "signal_ebgm"]]
    labels = {"signal_prr": "PRR", "signal_ror": "ROR",
              "signal_ic": "IC", "signal_ebgm": "EBGM"}
    combos = (
        flags[flags.any(axis=1)]
        .apply(lambda r: " + ".join(labels[c] for c in flags.columns if r[c]), axis=1)
        .value_counts()
        .head(10)
        .iloc[::-1]
    )

    n_all = int((signals[["signal_prr", "signal_ror", "signal_ic", "signal_ebgm"]]
                 .sum(axis=1) == 4).sum())
    # Neutral slate for the tally bars (the categorical hues belong to
    # SOCs); the reserved red marks the full-consensus tier only
    colors = [SIGNAL_RED if k == "PRR + ROR + IC + EBGM" else INK_MUTED for k in combos.index]

    fig = go.Figure(go.Bar(
        x=combos.values, y=combos.index, orientation="h",
        marker={"color": colors, "cornerradius": 4},
        text=[f"{v:,}" for v in combos.values],
        textposition=["inside" if v == combos.max() else "outside" for v in combos.values],
        insidetextanchor="end",
        textfont={"family": FONT_MONO, "size": 11.5, "color": INK},
    ))
    fig.update_layout(
        title=(
            "WHERE THE FOUR METHODS AGREE<br>"
            f"<span style='font-size:12px;color:{INK_MUTED}'>flag combinations across "
            f"PRR, ROR, BCPNN-IC, and MGPS-EBGM - {n_all:,} pairs are flagged by all "
            "four, the strongest tier of evidence</span>"
        ),
        xaxis={"title": "drug-event pairs", "showgrid": True},
        yaxis={"showgrid": False, "tickfont": {"family": FONT_MONO, "size": 11.5}},
        showlegend=False,
        height=520, width=1000,
        margin={"l": 200, "r": 90},
    )
    _save(fig, "method_agreement", out, 1000, 520)


# ----------------------------------------------------------------------
# Figure 5: drug fingerprints
# ----------------------------------------------------------------------

def drug_fingerprints(signals: pd.DataFrame, out: Path, n_drugs: int = 12) -> None:
    flagged = signals[(signals["n_methods_signal"] >= 2) & (signals["expected"] >= 0.5)].copy()
    flagged["soc_group"] = flagged["soc_name"].where(
        flagged["soc_name"].isin(SOC_COLORS), "Other SOCs"
    )
    top_drugs = (
        flagged.groupby("drug")
        .agg(n_signals=("event", "size"), total_reports=("n_reports", "sum"))
        .nlargest(n_drugs, "n_signals")
    )

    cols, rows_n = 4, math.ceil(n_drugs / 4)
    fig = make_subplots(
        rows=rows_n, cols=cols, specs=[[{"type": "polar"}] * cols for _ in range(rows_n)],
        subplot_titles=[
            f"{d.title()}<br><span style='font-size:10px;color:{INK_MUTED}'>"
            f"{int(r.n_signals)} signals | {int(r.total_reports):,} reports</span>"
            for d, r in top_drugs.iterrows()
        ],
        horizontal_spacing=0.06, vertical_spacing=0.16,
    )

    # Petals cover the seven color-coded SOCs only. Uncoded PTs would form
    # one giant slate petal that makes every glyph identical, which defeats
    # the point of a fingerprint; the per-drug signal totals in the titles
    # still count everything.
    order = list(SOC_COLORS)
    for i, (drug, _) in enumerate(top_drugs.iterrows()):
        r_i, c_i = i // cols + 1, i % cols + 1
        prof = (
            flagged[flagged["drug"] == drug]
            .groupby("soc_group", observed=True)["event"].size()
            .reindex(order, fill_value=0)
        )
        fig.add_trace(
            go.Barpolar(
                r=np.sqrt(prof.values),  # sqrt so area, not radius, tracks count
                theta=np.linspace(0, 360, len(order), endpoint=False),
                width=[360 / len(order) * 0.82] * len(order),
                marker={"color": [SOC_COLORS.get(s, OTHER_SOC) for s in order]},
                opacity=0.92, showlegend=False,
                customdata=np.stack([order, prof.values], axis=1),
                hovertemplate=f"<b>{drug.title()}</b><br>%{{customdata[0]}}: "
                              "%{customdata[1]} signals<extra></extra>",
            ),
            row=r_i, col=c_i,
        )

    fig.update_polars(
        radialaxis={"visible": False},
        angularaxis={"visible": False},
        bgcolor=DARK_PANEL,
    )
    fig.update_annotations(font={"family": FONT_MONO, "size": 12, "color": INK})

    # Legend: one dummy marker per SOC hue (barpolar traces stay unlabeled)
    for soc, hue in SOC_COLORS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker={"color": hue, "size": 9, "symbol": "square"},
            name=soc.split(" disorders")[0], showlegend=True,
        ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    fig.update_layout(
        title=(
            "DRUG SAFETY FINGERPRINTS<br>"
            f"<span style='font-size:12px;color:{INK_MUTED}'>the twelve most-signaled "
            "ingredients - each petal is a color-coded system organ class, petal "
            "area is the number of well-supported signals in it (>= 2 methods)</span>"
        ),
        legend={"orientation": "h", "y": -0.04},
        margin={"t": 130},
        height=300 * rows_n + 170, width=1200,
    )
    _save(fig, "drug_fingerprints", out, 1200, 300 * rows_n + 170)


@click.command()
@click.option("--results", type=click.Path(path_type=Path), default=Path("results"))
@click.option("--out", type=click.Path(path_type=Path), default=Path("docs"))
def main(results: Path, out: Path):
    """Render all signature figures from a completed pipeline run."""
    register_template()
    signals = pd.read_parquet(results / "signals.parquet")
    logger.info(f"Rendering figures from {len(signals):,} scored pairs")

    shrinkage_comets(signals, out)
    signal_spectrum(signals, out)
    volcano(signals, out)
    method_agreement(signals, out)
    drug_fingerprints(signals, out)
    logger.info("All figures rendered")


if __name__ == "__main__":
    main()

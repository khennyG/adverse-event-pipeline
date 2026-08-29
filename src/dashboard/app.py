"""Streamlit dashboard: the signal detection control room.

Four views over the pipeline's results directory:

  Signal Browser - filter and rank every scored drug-event pair
  Drug Profile   - one ingredient's full event landscape and fingerprint
  Pair Detail    - the 2x2 table, all four methods, and case drill-down
  Methods        - the math, thresholds, and this run's headline numbers

Run:  streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.viz.theme import (
    DARK_BG,
    DARK_PANEL,
    INK,
    INK_MUTED,
    NOISE,
    SIGNAL_RED,
    SOC_COLORS,
    register_template,
    soc_color,
)

RESULTS = Path("results")
PROCESSED = Path("data/processed")

st.set_page_config(
    page_title="FAERS Signal Detection",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

register_template()

st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {DARK_BG}; }}
      section[data-testid="stSidebar"] {{ background-color: {DARK_PANEL}; }}
      h1, h2, h3 {{ font-family: Menlo, monospace !important; color: {INK} !important; }}
      .metric-label {{ color: {INK_MUTED}; font-family: Menlo, monospace; font-size: 0.75rem;
                       text-transform: uppercase; letter-spacing: 0.08em; }}
      .metric-value {{ color: {INK}; font-family: Menlo, monospace; font-size: 1.6rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_signals() -> pd.DataFrame | None:
    path = RESULTS / "signals.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data
def load_summary() -> dict:
    path = RESULTS / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data
def load_cases(drug: str, event: str, limit: int = 200) -> pd.DataFrame:
    import duckdb

    con = duckdb.connect()
    try:
        return con.execute(
            """
            select caseid, quarter, age_years, sex, reporter_country,
                   event_dt, serious_outcome
            from read_parquet(?)
            where ingredient = ? and pt = ?
            group by all
            limit ?
            """,
            [str(PROCESSED / "flat" / "*.parquet"), drug, event, limit],
        ).df()
    finally:
        con.close()


def metric(col, label: str, value) -> None:
    col.markdown(
        f"<div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div>",
        unsafe_allow_html=True,
    )


def main():
    signals = load_signals()
    summary = load_summary()

    st.sidebar.title("FAERS SIGNALS")
    if summary:
        st.sidebar.caption(
            f"{summary['cases']:,} cases | {'-'.join(summary['quarters'][:1] + summary['quarters'][-1:])}"
        )
    page = st.sidebar.radio(
        "View", ["Signal Browser", "Drug Profile", "Pair Detail", "Methods"]
    )

    if signals is None:
        st.warning(
            "No results found. Run the pipeline first: "
            "`python -m src.main run --start 2024Q1 --end 2024Q4`"
        )
        return

    if page == "Signal Browser":
        signal_browser(signals, summary)
    elif page == "Drug Profile":
        drug_profile(signals)
    elif page == "Pair Detail":
        pair_detail(signals)
    else:
        methods_page(summary)


def signal_browser(signals: pd.DataFrame, summary: dict):
    st.header("Signal Browser")

    c1, c2, c3, c4 = st.columns(4)
    metric(c1, "pairs scored", f"{summary.get('pairs_scored', len(signals)):,}")
    metric(c2, "flagged by all 4 methods", f"{summary.get('signals_all_methods', 0):,}")
    metric(c3, "FDR significant", f"{summary.get('fdr_significant', 0):,}")
    metric(c4, "ingredients", f"{summary.get('ingredients', 0):,}")
    st.divider()

    f1, f2, f3, f4 = st.columns([2, 2, 1.5, 1.5])
    drug_q = f1.text_input("Drug contains")
    event_q = f2.text_input("Event contains")
    method = f3.selectbox("Flagged by", ["Any method", "All 4 methods", "PRR", "ROR", "IC", "EBGM"])
    min_n = f4.number_input("Min reports", 3, 1000, 3)

    df = signals
    if drug_q:
        df = df[df["drug"].str.contains(drug_q.upper(), regex=False, na=False)]
    if event_q:
        df = df[df["event"].str.contains(event_q.upper(), regex=False, na=False)]
    df = df[df["n_reports"] >= min_n]
    flag_map = {"PRR": "signal_prr", "ROR": "signal_ror", "IC": "signal_ic", "EBGM": "signal_ebgm"}
    if method == "All 4 methods":
        df = df[df["n_methods_signal"] == 4]
    elif method in flag_map:
        df = df[df[flag_map[method]]]
    else:
        df = df[df["n_methods_signal"] >= 1]

    st.caption(f"{len(df):,} pairs match")
    show = df.nlargest(500, "ebgm")[
        ["drug", "event", "soc_name", "n_reports", "prr", "ror",
         "ic025", "ebgm", "eb05", "p_adjusted", "n_methods_signal"]
    ]
    st.dataframe(
        show.style.format({
            "prr": "{:.1f}", "ror": "{:.1f}", "ic025": "{:.2f}",
            "ebgm": "{:.1f}", "eb05": "{:.1f}", "p_adjusted": "{:.1e}",
        }),
        use_container_width=True, height=480,
    )


def drug_profile(signals: pd.DataFrame):
    st.header("Drug Profile")
    drugs = sorted(signals["drug"].unique())
    default = drugs.index("WARFARIN") if "WARFARIN" in drugs else 0
    drug = st.selectbox("Ingredient", drugs, index=default)

    df = signals[signals["drug"] == drug]
    flagged = df[df["n_methods_signal"] >= 1]

    c1, c2, c3 = st.columns(3)
    metric(c1, "events scored", f"{len(df):,}")
    metric(c2, "flagged signals", f"{len(flagged):,}")
    metric(c3, "reports (sum over pairs)", f"{int(df['n_reports'].sum()):,}")
    st.divider()

    left, right = st.columns([3, 2])

    with left:
        top = flagged.nlargest(20, "ebgm").iloc[::-1]
        fig = go.Figure(go.Bar(
            x=top["ebgm"], y=top["event"].str.title(), orientation="h",
            marker={"color": [soc_color(s) for s in top["soc_name"]], "cornerradius": 4},
            customdata=np.stack([top["eb05"], top["n_reports"]], axis=1),
            hovertemplate="EBGM %{x:.1f} (EB05 %{customdata[0]:.1f}) | N=%{customdata[1]}<extra></extra>",
        ))
        fig.add_vline(x=2, line={"color": SIGNAL_RED, "dash": "dash", "width": 1})
        fig.update_layout(
            title=f"TOP SIGNALS - {drug}", xaxis_title="EBGM",
            height=560, showlegend=False, margin={"l": 10},
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        order = list(SOC_COLORS) + ["Other SOCs"]
        prof = (
            flagged.assign(
                soc_group=flagged["soc_name"].where(
                    flagged["soc_name"].isin(SOC_COLORS), "Other SOCs"
                )
            )
            .groupby("soc_group")["event"].size()
            .reindex(order, fill_value=0)
        )
        fig = go.Figure(go.Barpolar(
            r=np.sqrt(prof.values),
            theta=np.linspace(0, 360, len(order), endpoint=False),
            width=[360 / len(order) * 0.82] * len(order),
            marker={"color": [SOC_COLORS.get(s, NOISE) for s in order]},
            customdata=np.stack([order, prof.values], axis=1),
            hovertemplate="%{customdata[0]}: %{customdata[1]} signals<extra></extra>",
        ))
        fig.update_polars(
            radialaxis={"visible": False}, angularaxis={"visible": False},
            bgcolor=DARK_PANEL,
        )
        fig.update_layout(title="SAFETY FINGERPRINT", height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Each petal is a system organ class; petal area is the number of "
            "flagged signals in it."
        )


def pair_detail(signals: pd.DataFrame):
    st.header("Pair Detail")
    c1, c2 = st.columns(2)
    drug = c1.text_input("Drug (exact ingredient)", "WARFARIN").upper().strip()
    event = c2.text_input("Event (exact MedDRA PT)", "GASTROINTESTINAL HAEMORRHAGE").upper().strip()

    hit = signals[(signals["drug"] == drug) & (signals["event"] == event)]
    if hit.empty:
        st.info("No scored pair for that combination (needs at least 3 co-reports).")
        return
    row = hit.iloc[0]

    st.subheader("Contingency")
    a, b, c, d = int(row["a"]), int(row["b"]), int(row["c"]), int(row["d"])
    st.table(pd.DataFrame(
        {"event": [f"{a:,}", f"{c:,}"], "no event": [f"{b:,}", f"{d:,}"]},
        index=[drug.title(), "all other drugs"],
    ))
    st.caption(f"expected co-reports under independence: {row['expected']:.1f}")

    st.subheader("Methods")
    m = pd.DataFrame({
        "method": ["PRR", "ROR", "BCPNN IC", "MGPS EBGM"],
        "estimate": [row["prr"], row["ror"], row["ic"], row["ebgm"]],
        "conservative bound": [row["prr_lower"], row["ror_lower"], row["ic025"], row["eb05"]],
        "signal rule": ["PRR>=2 & chi2>=4 & N>=3", "ROR lower CI > 1",
                        "IC025 > 0", "EB05>=1 & EBGM>=2"],
        "flagged": [row["signal_prr"], row["signal_ror"], row["signal_ic"], row["signal_ebgm"]],
    })
    st.dataframe(
        m.style.format({"estimate": "{:.2f}", "conservative bound": "{:.2f}"}),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Cases")
    cases = load_cases(drug, event)
    if cases.empty:
        st.caption("No case rows found in the flat tables.")
    else:
        st.dataframe(cases, use_container_width=True, height=320)


def methods_page(summary: dict):
    st.header("Methods")
    st.markdown(
        """
Every method reads the same 2x2 contingency table for a drug-event pair:
`a` cases with both, `b` drug without event, `c` event without drug, `d` neither.

| Method | Estimate | Signal rule | Character |
|---|---|---|---|
| PRR | (a/(a+b)) / (c/(c+d)) | PRR >= 2, chi-squared >= 4, N >= 3 | MHRA's classical screen |
| ROR | (a*d)/(b*c) | 95% CI lower bound > 1 | odds-based, unbiased by drug total |
| BCPNN IC | log2 P(d,e)/(P(d)P(e)) | IC025 > 0 | WHO UMC's Bayesian screen |
| MGPS EBGM | posterior geometric mean of O/E | EB05 >= 1 and EBGM >= 2 | FDA's empirical Bayes shrinkage |

PRR chi-squared p-values additionally pass through Benjamini-Hochberg FDR
control; the Bayesian bounds carry their own multiplicity protection
through shrinkage. Top signals get an age/sex Mantel-Haenszel confounding
screen before anyone should take them seriously.

All signals here are statistical disproportionality, not causation: FAERS
is spontaneous reporting with unknown denominators, reporting bias, and
confounding by indication.
        """
    )
    if summary:
        st.divider()
        st.subheader("This run")
        st.json(summary)


if __name__ == "__main__":
    main()

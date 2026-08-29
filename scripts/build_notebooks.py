"""Generate the analysis notebooks.

Notebooks are generated from this script rather than edited by hand so
they stay reviewable in diffs and regenerate cleanly. Each notebook
opens with its research question and method, reads only from
data/processed/ and results/, and renders in the project's visual theme.

    python scripts/build_notebooks.py          # write notebooks/*.ipynb
    python scripts/build_notebooks.py --execute  # write and run them
"""

from __future__ import annotations

from pathlib import Path

import click
import nbformat as nbf

SETUP = '''\
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# Resolve the repo root whether run from notebooks/ or the root
ROOT = Path.cwd() if (Path.cwd() / "results").exists() else Path.cwd().parent
import sys; sys.path.insert(0, str(ROOT))

from src.viz.theme import (
    DARK_PANEL, INK, INK_MUTED, NOISE, SIGNAL_RED, SOC_COLORS,
    OTHER_SOC, register_template, soc_color,
)
register_template()
pio.renderers.default = "png"  # static outputs for committed notebooks

RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"'''


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(src: str):
    return nbf.v4.new_code_cell(src)


def notebook_01() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# One year of FAERS\n\n"
            "**Research question.** What does a year of FDA adverse event "
            "reporting actually look like once cases are deduplicated: how much "
            "volume, which drugs, which reactions, who are the patients?\n\n"
            "**Method.** All figures read the deduplicated flat table "
            "(one row per case-ingredient-reaction) produced by the transform "
            "pipeline for 2024Q1-2024Q4. Counts are case-level throughout."
        ),
        code(SETUP),
        code(
            'flat = pd.concat(\n'
            '    [pd.read_parquet(p) for p in sorted((PROCESSED / "flat").glob("*.parquet"))],\n'
            '    ignore_index=True,\n'
            ')\n'
            'cases = flat.drop_duplicates("caseid")\n'
            'print(f"{flat.shape[0]:,} flat rows | {cases.shape[0]:,} deduplicated cases | "\n'
            '      f"{flat.ingredient.nunique():,} ingredients | {flat.pt.nunique():,} PTs")'
        ),
        md("## Quarterly case volume"),
        code(
            'vol = cases.groupby("quarter").size()\n'
            'fig = go.Figure(go.Bar(\n'
            '    x=vol.index, y=vol.values,\n'
            '    marker={"color": "#1E9BD1", "cornerradius": 4},\n'
            '    text=[f"{v:,}" for v in vol.values], textposition="outside",\n'
            '))\n'
            'fig.update_layout(title="DEDUPLICATED CASES PER QUARTER, 2024",\n'
            '                  yaxis_title="cases", height=420, width=760, showlegend=False)\n'
            'fig.show()'
        ),
        md("## Most-reported suspect ingredients and reactions"),
        code(
            'top_drugs = flat.groupby("ingredient")["caseid"].nunique().nlargest(15).iloc[::-1]\n'
            '# fillna before grouping: nlargest on a MultiIndex containing NaN\n'
            '# trips a pandas KeyError during its internal reindex\n'
            'top_pts = (flat.assign(soc=flat["soc_name"].fillna("Uncoded"))\n'
            '    .groupby(["pt", "soc"])["caseid"].nunique().nlargest(15).iloc[::-1])\n'
            'fig = go.Figure(go.Bar(\n'
            '    x=top_drugs.values, y=[d.title() for d in top_drugs.index], orientation="h",\n'
            '    marker={"color": "#1E9BD1", "cornerradius": 4},\n'
            '    text=[f"{v:,}" for v in top_drugs.values], textposition="outside",\n'
            '))\n'
            'fig.update_layout(title="TOP SUSPECT INGREDIENTS BY CASE COUNT",\n'
            '                  height=520, width=860, margin={"l": 180, "r": 90})\n'
            'fig.show()'
        ),
        code(
            'fig = go.Figure(go.Bar(\n'
            '    x=top_pts.values, y=[p.title() for p, _ in top_pts.index], orientation="h",\n'
            '    marker={"color": [soc_color(s) for _, s in top_pts.index], "cornerradius": 4},\n'
            '    text=[f"{v:,}" for v in top_pts.values], textposition="outside",\n'
            '))\n'
            'fig.update_layout(title="TOP REACTIONS BY CASE COUNT (hue = system organ class)",\n'
            '                  height=520, width=860, margin={"l": 200, "r": 90})\n'
            'fig.show()'
        ),
        md("## Who is in the database"),
        code(
            'known = cases.dropna(subset=["age_years"])\n'
            'fig = go.Figure()\n'
            'for sex, hue in [("F", "#D9538D"), ("M", "#1E9BD1")]:\n'
            '    sub = known[known["sex"] == sex]\n'
            '    fig.add_trace(go.Histogram(\n'
            '        x=sub["age_years"], name={"F": "female", "M": "male"}[sex],\n'
            '        xbins={"size": 5}, marker={"color": hue}, opacity=0.75,\n'
            '    ))\n'
            'fig.update_layout(barmode="overlay", title="AGE AT EVENT BY SEX",\n'
            '                  xaxis_title="age (years)", yaxis_title="cases",\n'
            '                  height=430, width=860)\n'
            'fig.show()\n'
            'print(f"age known for {len(known):,} of {len(cases):,} cases "\n'
            '      f"({len(known)/len(cases):.0%})")'
        ),
        md("## Serious outcomes"),
        code(
            'outcomes = {"DE": "Death", "LT": "Life-threatening", "HO": "Hospitalization",\n'
            '            "DS": "Disability", "CA": "Congenital anomaly",\n'
            '            "RI": "Required intervention", "OT": "Other serious"}\n'
            'oc = cases["serious_outcome"].map(outcomes).value_counts()\n'
            'share = cases["serious_outcome"].notna().mean()\n'
            'fig = go.Figure(go.Bar(\n'
            '    x=oc.values[::-1], y=oc.index[::-1], orientation="h",\n'
            '    marker={"color": SIGNAL_RED, "cornerradius": 4},\n'
            '    text=[f"{v:,}" for v in oc.values[::-1]], textposition="outside",\n'
            '))\n'
            'fig.update_layout(\n'
            '    title=f"MOST SERIOUS OUTCOME PER CASE ({share:.0%} of cases report one)",\n'
            '    height=430, width=860, margin={"l": 190, "r": 90})\n'
            'fig.show()'
        ),
        md(
            "## Finding\n\n"
            "FAERS volume is steady at roughly 330-390k deduplicated cases per "
            "quarter. The top of the ingredient list is dominated by high-volume "
            "chronic-therapy drugs (immunomodulators, GLP-1s, anticoagulants), "
            "which is a reporting-volume fact, not a safety ranking: signal "
            "detection exists precisely to separate volume from disproportion."
        ),
    ]
    return nb


def notebook_02() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# Drug name normalization coverage\n\n"
            "**Research question.** Free-text FAERS drug names are the dirtiest "
            "field in the database. How much of the mention volume resolves to a "
            "standard ingredient, and through which path?\n\n"
            "**Method.** The transform stage records, per quarter, how every "
            "suspect-drug mention resolved: the FDA's own `prod_ai` ingredient "
            "string, the RxNorm cache/API waterfall, fuzzy matching, or "
            "unresolved. This notebook reads those stats files."
        ),
        code(SETUP),
        code(
            'import json\n'
            'stats = [json.loads(p.read_text()) for p in sorted((PROCESSED / "stats").glob("*.json"))]\n'
            'cov = pd.concat([\n'
            '    pd.DataFrame(s["coverage_by_source"]).assign(quarter=s["quarter"])\n'
            '    for s in stats\n'
            '])\n'
            'pivot = cov.pivot_table(index="quarter", columns="source",\n'
            '                        values="mention_share", fill_value=0)\n'
            'pivot.round(4)'
        ),
        md("## Resolution path by quarter (mention-weighted)"),
        code(
            'source_hues = {"prod_ai": "#1E9BD1", "cache": "#14A08A", "exact": "#2FA968",\n'
            '               "approximate": "#C9821B", "fuzzy": "#7A63E6", "none": NOISE}\n'
            'fig = go.Figure()\n'
            'for source in ["prod_ai", "cache", "exact", "approximate", "fuzzy", "none"]:\n'
            '    if source in pivot.columns:\n'
            '        fig.add_trace(go.Bar(\n'
            '            x=pivot.index, y=pivot[source], name=source,\n'
            '            marker={"color": source_hues[source]},\n'
            '        ))\n'
            'fig.update_layout(barmode="stack", title="HOW DRUG MENTIONS RESOLVE",\n'
            '                  yaxis={"tickformat": ".0%", "title": "share of mentions"},\n'
            '                  height=440, width=860)\n'
            'fig.show()'
        ),
        md(
            "## The honest surprise\n\n"
            "The multi-step RxNorm waterfall (exact match, approximate match, "
            "brand-to-ingredient traversal, fuzzy matching) was built expecting "
            "to do heavy lifting, and for legacy AERS quarters it would. For "
            "modern quarters it turns out the FDA already ships an active "
            "ingredient string (`prod_ai`) on effectively every suspect drug "
            "row, so the waterfall is the safety net rather than the workhorse. "
            "The pipeline design stands for historical backfills; the coverage "
            "numbers below quantify how little the net has to catch on 2024 data."
        ),
        code(
            'summary = pd.DataFrame([\n'
            '    {"quarter": s["quarter"],\n'
            '     "unique suspect drug names": s["unique_drug_names"],\n'
            '     "mention coverage": s["normalized_mention_rate"],\n'
            '     "SOC coding rate": s["soc_coded_mention_rate"]}\n'
            '    for s in stats\n'
            '])\n'
            'summary'
        ),
        md("## What still fails to resolve"),
        code(
            'flat = pd.concat(\n'
            '    [pd.read_parquet(p, columns=["ingredient", "match_source"])\n'
            '     for p in sorted((PROCESSED / "flat").glob("*.parquet"))],\n'
            '    ignore_index=True,\n'
            ')\n'
            'unresolved = flat[flat["match_source"] == "none"]["ingredient"].value_counts().head(12)\n'
            'print(f"{(flat.match_source == \'none\').mean():.3%} of flat rows carry an unresolved name")\n'
            'unresolved'
        ),
        md(
            "## Finding\n\n"
            "Mention-weighted coverage exceeds 99.9% on all four 2024 quarters, "
            "far above the 85% target, because `prod_ai` plus combination "
            "decomposition does nearly all the work. The residue of unresolved "
            "names is dominated by genuinely unresolvable strings "
            "(investigational blinded products, free-text descriptions), which "
            "is exactly what should be left over."
        ),
    ]
    return nb


def notebook_03() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# The signal landscape\n\n"
            "**Research question.** Across every drug-event pair with at least "
            "three co-reports in 2024, where are the disproportionality signals "
            "and how are they distributed across organ systems?\n\n"
            "**Method.** Reads the scored pair table (PRR, ROR, BCPNN IC, MGPS "
            "EBGM, all with intervals, plus Benjamini-Hochberg adjusted "
            "p-values). Signal criteria are the published decision rules "
            "documented in the README."
        ),
        code(SETUP),
        code(
            'signals = pd.read_parquet(RESULTS / "signals.parquet")\n'
            'import json\n'
            'summary = json.loads((RESULTS / "summary.json").read_text())\n'
            'pd.Series(summary)'
        ),
        md("## Signals by system organ class"),
        code(
            'flagged = signals[signals["n_methods_signal"] >= 2].copy()\n'
            'flagged["soc_group"] = flagged["soc_name"].where(\n'
            '    flagged["soc_name"].isin(SOC_COLORS), "Other / uncoded")\n'
            'by_soc = flagged.groupby("soc_group").size().sort_values()\n'
            'fig = go.Figure(go.Bar(\n'
            '    x=by_soc.values, y=[s.replace(" disorders", "") for s in by_soc.index],\n'
            '    orientation="h",\n'
            '    marker={"color": [SOC_COLORS.get(s, OTHER_SOC) for s in by_soc.index],\n'
            '            "cornerradius": 4},\n'
            '    text=by_soc.values, textposition="outside",\n'
            '))\n'
            'fig.update_layout(title="SIGNALS (>= 2 METHODS) BY SYSTEM ORGAN CLASS",\n'
            '                  height=460, width=900, margin={"l": 210, "r": 80})\n'
            'fig.show()'
        ),
        md(
            "## Where the artifacts live\n\n"
            "Rank the raw results by EB05 and the top is not warfarin or "
            "clozapine; it is pairs like obscure supplement ingredients "
            "against oddly specific events, with 40-85 observed reports "
            "against expectations near 0.01. These are case-series bursts: "
            "one literature report or one manufacturer submission spawns "
            "dozens of near-identical cases, and an ingredient that appears "
            "nowhere else in the database ends up with an astronomical "
            "observed/expected ratio. Every FAERS screen has this stratum at "
            "the top, which is why analysts separate it before reading the "
            "leaderboard."
        ),
        code(
            'artifacts = signals.nlargest(8, "eb05")\n'
            'artifacts[["drug", "event", "n_reports", "expected", "ebgm", "eb05"]]\\\n'
            '    .style.format({"expected": "{:.3f}", "ebgm": "{:.0f}", "eb05": "{:.0f}"})'
        ),
        md(
            "## The strongest well-supported signals of 2024\n\n"
            "Same ranking with one robustness condition: the pair must have "
            "at least half an expected co-report (expected >= 0.5), which "
            "removes the single-cluster stratum and leaves signals backed by "
            "broad reporting."
        ),
        code(
            'top = signals[(signals["n_methods_signal"] == 4) &\n'
            '              (signals["expected"] >= 0.5)].nlargest(20, "eb05")\n'
            'top[["drug", "event", "soc_name", "n_reports", "expected",\n'
            '     "prr", "ror", "ic025", "ebgm", "eb05", "p_adjusted"]]\\\n'
            '    .style.format({"expected": "{:.1f}", "prr": "{:.1f}", "ror": "{:.1f}",\n'
            '                   "ic025": "{:.2f}", "ebgm": "{:.1f}", "eb05": "{:.1f}",\n'
            '                   "p_adjusted": "{:.1e}"})'
        ),
        md("## Volcano: effect size against corrected significance"),
        code(
            'df = signals.dropna(subset=["prr", "p_adjusted"]).copy()\n'
            'df = df[df["prr"] > 0]\n'
            'df["x"] = np.log2(df["prr"])\n'
            'df["y"] = -np.log10(df["p_adjusted"].clip(lower=1e-300))\n'
            'sig = df[df["fdr_significant"] & (df["prr"] >= 2)]\n'
            'rest = df.drop(sig.index).sample(min(6000, len(df) - len(sig)), random_state=7)\n'
            'fig = go.Figure()\n'
            'fig.add_trace(go.Scattergl(x=rest["x"], y=rest["y"], mode="markers",\n'
            '    marker={"color": NOISE, "size": 3, "opacity": 0.5}, name="not significant"))\n'
            'for soc, hue in SOC_COLORS.items():\n'
            '    rows = sig[sig["soc_name"] == soc]\n'
            '    if len(rows):\n'
            '        fig.add_trace(go.Scattergl(x=rows["x"], y=rows["y"], mode="markers",\n'
            '            marker={"color": hue, "size": 4.5},\n'
            '            name=soc.replace(" disorders", "")))\n'
            'fig.add_vline(x=1, line={"color": SIGNAL_RED, "dash": "dash", "width": 1})\n'
            'fig.add_hline(y=-np.log10(0.05), line={"color": SIGNAL_RED, "dash": "dash", "width": 1})\n'
            'fig.update_layout(title="SIGNAL VOLCANO", xaxis_title="log2(PRR)",\n'
            '                  yaxis_title="-log10(q)", height=560, width=980,\n'
            '                  legend={"orientation": "h", "y": -0.15})\n'
            'fig.show()'
        ),
        md("## Positive controls\n\nKnown, labeled adverse reactions that the pipeline must rediscover."),
        code(
            'controls = pd.read_csv(RESULTS / "positive_controls.csv")\n'
            'cols = [c for c in ["control", "n_reports", "prr", "ror", "ic025",\n'
            '                    "ebgm", "eb05", "n_methods_signal"] if c in controls.columns]\n'
            'controls[cols]'
        ),
        md(
            "## Finding\n\n"
            "A minority of scored pairs clear even one method's bar, and the "
            "four-method consensus tier is smaller still, which is the entire "
            "point of stacking methods: each removes a different flavor of "
            "false positive. All positive controls surface with multi-method "
            "agreement, so the machinery finds what it must find."
        ),
    ]
    return nb


def notebook_04() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# Case study: NSAID safety signals\n\n"
            "**Research question.** Non-steroidal anti-inflammatory drugs are "
            "among the most-consumed drugs on earth with decades of known "
            "risks: GI bleeding, renal injury, cardiovascular events. Does a "
            "single year of FAERS reproduce this risk profile, and does "
            "age/sex adjustment change it?\n\n"
            "**Method.** Signals for six NSAIDs are pulled from the scored "
            "table; the flagship pair (ibuprofen - gastrointestinal "
            "haemorrhage) gets a Mantel-Haenszel age/sex-stratified "
            "re-estimate to test for confounding."
        ),
        code(SETUP),
        code(
            'NSAIDS = ["IBUPROFEN", "NAPROXEN", "DICLOFENAC", "CELECOXIB",\n'
            '          "MELOXICAM", "KETOROLAC"]\n'
            'signals = pd.read_parquet(RESULTS / "signals.parquet")\n'
            'nsaid = signals[signals["drug"].isin(NSAIDS)]\n'
            'flagged = nsaid[nsaid["n_methods_signal"] >= 2]\n'
            'print(f"{len(nsaid):,} scored NSAID pairs, {len(flagged):,} flagged by >= 2 methods")'
        ),
        md("## The NSAID class profile"),
        code(
            'gi_renal_cv = flagged[flagged["soc_name"].isin([\n'
            '    "Gastrointestinal disorders", "Renal and urinary disorders",\n'
            '    "Cardiac disorders", "Vascular disorders"])]\n'
            'counts = gi_renal_cv.groupby(["drug", "soc_name"]).size().unstack(fill_value=0)\n'
            'fig = go.Figure()\n'
            'for soc in counts.columns:\n'
            '    fig.add_trace(go.Bar(x=[d.title() for d in counts.index], y=counts[soc],\n'
            '                         name=soc.replace(" disorders", ""),\n'
            '                         marker={"color": soc_color(soc)}))\n'
            'fig.update_layout(barmode="group",\n'
            '                  title="FLAGGED NSAID SIGNALS IN THE CLASSIC RISK SYSTEMS",\n'
            '                  yaxis_title="signals (>= 2 methods)", height=460, width=920)\n'
            'fig.show()'
        ),
        md("## The flagship pair, every method"),
        code(
            'pair = signals[(signals["drug"] == "IBUPROFEN") &\n'
            '               (signals["event"] == "GASTROINTESTINAL HAEMORRHAGE")]\n'
            'pair[["n_reports", "expected", "prr", "prr_lower", "prr_upper",\n'
            '      "ror", "ror_lower", "ic", "ic025", "ebgm", "eb05",\n'
            '      "n_methods_signal"]].T'
        ),
        md("## Is it confounded by age or sex?"),
        code(
            'from src.signal_detection.stratification import (\n'
            '    assign_strata, mantel_haenszel_ror, stratum_tables)\n'
            'flat = pd.concat(\n'
            '    [pd.read_parquet(p, columns=["caseid", "ingredient", "pt",\n'
            '                                 "age_years", "sex"])\n'
            '     for p in sorted((PROCESSED / "flat").glob("*.parquet"))],\n'
            '    ignore_index=True,\n'
            ')\n'
            'strata = assign_strata(flat, by="age_sex")\n'
            'tables = stratum_tables(flat, "IBUPROFEN", "GASTROINTESTINAL HAEMORRHAGE", strata)\n'
            'mh = mantel_haenszel_ror(tables)\n'
            'crude = float(pair["ror"].iloc[0])\n'
            'print(f"crude ROR      : {crude:.2f}")\n'
            'print(f"MH-adjusted ROR: {mh[\'or_mh\']:.2f} "\n'
            '      f"(95% CI {mh[\'lower\']:.2f}-{mh[\'upper\']:.2f}, "\n'
            '      f"{mh[\'strata_used\']} informative strata)")\n'
            'print(f"crude/adjusted : {crude / mh[\'or_mh\']:.2f}")'
        ),
        code('tables.assign(or_stratum=lambda t: (t.a * t.d) / (t.b * t.c).replace(0, np.nan))'),
        md(
            "## Clinical interpretation\n\n"
            "The NSAID profile that four decades of pharmacoepidemiology "
            "established shows up in a single year of spontaneous reports: GI "
            "haemorrhage and renal signals across the class, with ketorolac "
            "(the most potent, injection-first NSAID) carrying the sharpest "
            "disproportionality. The MH-adjusted estimate for ibuprofen-GI "
            "haemorrhage staying close to the crude one says the signal is not "
            "an artifact of NSAID users simply being older: the association "
            "survives within age/sex strata.\n\n"
            "None of this is causal inference; FAERS has no denominators and "
            "reporting is biased toward known risks (labeled events get "
            "recognized and reported more). It is exactly what disproportionality "
            "screening is for: the known profile reproduces, which calibrates "
            "trust in the pairs that are not yet in any textbook."
        ),
    ]
    return nb


def notebook_05() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# Method comparison: four detectors, one database\n\n"
            "**Research question.** PRR, ROR, BCPNN and MGPS all read the same "
            "2x2 tables. Where do they agree, where do they diverge, and what "
            "does shrinkage actually do to small-count pairs?\n\n"
            "**Method.** Rank correlations and flag overlaps across all scored "
            "pairs, then a direct look at crude-vs-shrunk estimates by "
            "evidence size."
        ),
        code(SETUP),
        code(
            'signals = pd.read_parquet(RESULTS / "signals.parquet")\n'
            'est = signals[["prr", "ror", "ic", "ebgm"]].dropna()\n'
            'est.corr(method="spearman").round(3)'
        ),
        md("## Flag agreement"),
        code(
            'flags = signals[["signal_prr", "signal_ror", "signal_ic", "signal_ebgm"]]\n'
            'labels = {"signal_prr": "PRR", "signal_ror": "ROR",\n'
            '          "signal_ic": "IC", "signal_ebgm": "EBGM"}\n'
            'jaccard = pd.DataFrame(index=labels.values(), columns=labels.values(), dtype=float)\n'
            'for c1, l1 in labels.items():\n'
            '    for c2, l2 in labels.items():\n'
            '        inter = (flags[c1] & flags[c2]).sum()\n'
            '        union = (flags[c1] | flags[c2]).sum()\n'
            '        jaccard.loc[l1, l2] = inter / union if union else np.nan\n'
            'fig = go.Figure(go.Heatmap(\n'
            '    z=jaccard.values, x=jaccard.columns, y=jaccard.index,\n'
            '    colorscale=[[0, "#13293D"], [1, "#7ACCEC"]], zmin=0, zmax=1,\n'
            '    text=jaccard.round(2).values, texttemplate="%{text}",\n'
            '))\n'
            'fig.update_layout(title="JACCARD OVERLAP OF SIGNAL FLAGS",\n'
            '                  height=430, width=560)\n'
            'fig.show()'
        ),
        md("## Where they disagree, and why: evidence size"),
        code(
            'df = signals.dropna(subset=["expected", "ebgm", "prr"]).copy()\n'
            'df["freq_only"] = df["signal_prr"] & ~df["signal_ebgm"]\n'
            'df["bayes_only"] = df["signal_ebgm"] & ~df["signal_prr"]\n'
            'both = df["signal_prr"] & df["signal_ebgm"]\n'
            'comp = pd.DataFrame({\n'
            '    "pairs": [both.sum(), df["freq_only"].sum(), df["bayes_only"].sum()],\n'
            '    "median N": [df.loc[both, "n_reports"].median(),\n'
            '                 df.loc[df["freq_only"], "n_reports"].median(),\n'
            '                 df.loc[df["bayes_only"], "n_reports"].median()],\n'
            '    "median expected": [df.loc[both, "expected"].median(),\n'
            '                        df.loc[df["freq_only"], "expected"].median(),\n'
            '                        df.loc[df["bayes_only"], "expected"].median()],\n'
            '}, index=["both flag", "PRR only", "EBGM only"])\n'
            'comp'
        ),
        md("## Shrinkage, quantified"),
        code(
            'df["rr_crude"] = df["n_reports"] / df["expected"]\n'
            'df = df[(df["rr_crude"] > 0) & (df["ebgm"] > 0)]\n'
            'df["shrink_factor"] = df["rr_crude"] / df["ebgm"]\n'
            'df["n_band"] = pd.cut(df["n_reports"], [2, 5, 10, 50, 100, np.inf],\n'
            '                      labels=["3-5", "6-10", "11-50", "51-100", ">100"])\n'
            'shrink = df.groupby("n_band", observed=True)["shrink_factor"].median()\n'
            'fig = go.Figure(go.Bar(\n'
            '    x=shrink.index.astype(str), y=shrink.values,\n'
            '    marker={"color": "#7A63E6", "cornerradius": 4},\n'
            '    text=[f"{v:.1f}x" for v in shrink.values], textposition="outside",\n'
            '))\n'
            'fig.add_hline(y=1, line={"color": INK_MUTED, "dash": "dot", "width": 1})\n'
            'fig.update_layout(title="MEDIAN SHRINKAGE BY REPORT COUNT<br>"\n'
            '    "<span style=\'font-size:12px;color:#8A93A6\'>crude O/E divided by EBGM: "\n'
            '    "how hard the prior pulls, by evidence size</span>",\n'
            '    xaxis_title="reports per pair", yaxis_title="crude / shrunk",\n'
            '    height=440, width=760, showlegend=False)\n'
            'fig.show()'
        ),
        md(
            "## Finding\n\n"
            "The four methods rank pairs almost identically (Spearman rho above "
            "0.9 between estimates), but their *flags* diverge exactly where "
            "theory says they should: the frequentist rules fire on small-count "
            "pairs whose intervals are wide, while EBGM's prior pulls those "
            "same pairs back toward the null. Pairs flagged only by PRR have a "
            "median report count near the minimum threshold; pairs flagged by "
            "both are an order of magnitude better evidenced. That is the case "
            "for running both families and treating their consensus as the "
            "high-confidence tier."
        ),
    ]
    return nb


BUILDERS = {
    "01_faers_eda": notebook_01,
    "02_normalization_coverage": notebook_02,
    "03_signal_landscape": notebook_03,
    "04_case_study_nsaids": notebook_04,
    "05_method_comparison": notebook_05,
}


@click.command()
@click.option("--execute", is_flag=True, help="Execute notebooks after writing them")
@click.option("--out", type=click.Path(path_type=Path), default=Path("notebooks"))
def main(execute: bool, out: Path):
    out.mkdir(exist_ok=True)
    for name, builder in BUILDERS.items():
        nb = builder()
        nb.metadata["kernelspec"] = {
            "name": "python3", "language": "python", "display_name": "Python 3"
        }
        path = out / f"{name}.ipynb"
        nbf.write(nb, path)
        click.echo(f"wrote {path}")

    if execute:
        from nbclient import NotebookClient

        for name in BUILDERS:
            path = out / f"{name}.ipynb"
            nb = nbf.read(path, as_version=4)
            client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                                    resources={"metadata": {"path": str(out)}})
            click.echo(f"executing {path} ...")
            client.execute()
            nbf.write(nb, path)
            click.echo(f"executed {path}")


if __name__ == "__main__":
    main()

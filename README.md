# FAERS Adverse Event Signal Detection Pipeline

A pharmacovigilance pipeline that ingests the FDA's Adverse Event Reporting
System (FAERS), deduplicates and normalizes it, and screens every drug-event
pair with four disproportionality methods: PRR, ROR, BCPNN, and MGPS. The
kind of system pharma safety teams and regulators run internally, built
end to end and run on real data.

Everything below is from an actual run over the four 2024 quarters:
**1,214,808 deduplicated cases**, **4,749 ingredients**,
**472,082 drug-event pairs scored**. The pipeline re-runs itself
quarterly through GitHub Actions and commits its own results.

![Bayesian shrinkage comets](docs/img/shrinkage_comets.png)

Each comet is one drug-event pair falling from its crude observed/expected
ratio to its empirical-Bayes estimate (EBGM). This picture is the argument
for the whole Bayesian half of the pipeline: pairs with thin evidence
collapse toward the null, real signals barely move. Interactive versions of
every figure live in [docs/interactive/](docs/interactive/).

## What it does

```
FDA FAERS quarterly archives (2004Q1 - present, legacy AERS + modern formats)
        |
        v
  EXTRACT    streaming downloads -> parse 7 quarterly tables -> Parquet + DuckDB
        |          gate: schema, row counts, key integrity          (halt on fail)
        v
  TRANSFORM  dedup (caseversion + probabilistic content fingerprint)
             drug normalization (prod_ai -> RxNorm API -> fuzzy)
             MedDRA PT -> system organ class rollup
        |          gate: >= 85% normalization, dedup plausibility    (warn/halt)
        v
  DETECT     2x2 tables for every pair (N >= 3), then in parallel:
             PRR + chi-squared + BH-FDR | ROR + CI | BCPNN IC025 | MGPS EBGM/EB05
             age/sex Mantel-Haenszel confounding screen on top signals
        |          gate: positive controls must reappear             (halt on fail)
        v
  SERVE      FastAPI REST API | Streamlit dashboard | dbt marts | notebooks
```

## Results from the 2024 run

| | |
|---|---|
| Quarters processed | 2024Q1 - 2024Q4 |
| Raw reports parsed | 1,619,665 |
| Deduplicated cases analyzed | 1,214,808 |
| Drug-event pairs scored (N >= 3) | 472,082 |
| Flagged by at least one method | 319,607 |
| Flagged by all four methods | 279,147 |
| FDR-significant (BH q < 0.05) | 324,183 |
| Positive controls detected | 6 / 6 |

The positive-control gate is the pipeline auditing itself: six drug-event
pairs with decades of established causality (warfarin-GI haemorrhage,
clozapine-agranulocytosis, amiodarone-hypothyroidism,
metoclopramide-tardive dyskinesia, atorvastatin-rhabdomyolysis,
allopurinol-Stevens-Johnson syndrome) must resurface as signals or the run
fails. All of them did.

Three findings from the run that the raw counts hide:

- **The flag counts are dominated by the N >= 3 selection.** Only pairs
  co-reported at least three times get scored, and in a database where 92
  million drug-event combinations are possible and 99.5% never co-occur,
  reaching three co-reports is itself evidence of association. Requiring at
  least half an expected co-report as a robustness floor leaves 166,275
  four-method signals.
- **The top of the raw leaderboard is where the artifacts live.** Ranked by
  EB05, the strongest "signals" are case-series bursts: obscure ingredients
  whose entire FAERS presence is one cluster of near-identical reports
  (40-85 observed against 0.01 expected). Notebook 3 separates this stratum
  before reading the leaderboard, the way working safety teams do.
- **Demographics move most extreme signals.** In the age/sex Mantel-Haenszel
  screen, 77 of the top 100 EBGM signals shift by more than 1.5x after
  adjustment, which is exactly why the stratified re-estimate ships with
  the results instead of being left as future work.

![Signal spectrum](docs/img/signal_spectrum.png)

![Method agreement](docs/img/method_agreement.png)

![Drug fingerprints](docs/img/drug_fingerprints.png)

## The methods

Four detectors, one 2x2 table per drug-event pair, each with its published
decision rule. The full math, priors, and references are in
[docs/methods.md](docs/methods.md).

| Method | Statistic | Signal rule | Used by |
|---|---|---|---|
| PRR | proportional reporting ratio | PRR >= 2, chi2 >= 4, N >= 3 | MHRA |
| ROR | reporting odds ratio | 95% CI lower bound > 1 | Lareb, EMA practice |
| BCPNN | information component | IC025 > 0 | WHO Uppsala |
| MGPS | EBGM (empirical Bayes) | EB05 >= 1 and EBGM >= 2 | FDA |

Implementation notes that matter:

- **Everything is vectorized.** Scalar reference implementations exist for
  every method and the test suite proves the vectorized runner matches them
  exactly, plus a cross-check of the chi-squared against scipy's independent
  implementation. Scoring all 472,082 pairs, including fitting the MGPS
  prior on the whole database by maximum likelihood and inverting the
  posterior mixture CDF for EB05, takes minutes.
- **The MGPS prior is fitted, not defaulted.** The two-component Gamma
  mixture is estimated on the observed (count, expected) pairs by
  vectorized MLE in log-space, per DuMouchel's original formulation.
- **Multiplicity is handled per method family.** Frequentist p-values go
  through Benjamini-Hochberg; the Bayesian bounds shrink instead, which is
  their own multiplicity control.
- **Top signals get a confounding screen.** Crude versus Mantel-Haenszel
  age/sex-adjusted ROR, with the Robins-Breslow-Greenland variance. Signals
  whose crude estimate is mostly demographics get flagged in the output.

## Engineering decisions worth explaining

**Deduplication is content-aware.** FAERS contains the same real-world
event several times: follow-up versions (handled with caseversion logic,
including the cross-quarter case where a follow-up lands in a later file)
and true duplicates filed by different reporters. The probabilistic pass
fingerprints reports by demographics AND the set of suspect drugs AND the
set of reactions. An earlier version fingerprinted demographics only; at
FAERS scale that merges every 65-74 year old US female with an event in the
same month into one case. The test suite now has a regression test for
exactly that failure.

**Drug normalization is budgeted by frequency.** Free-text drug names are
resolved through a waterfall: the FDA's own `prod_ai` ingredient string,
then a persistent RxNorm cache, then the RxNav API (exact then approximate
match, walked to ingredients through RxNorm's own relationships, which also
decomposes combination products), then fuzzy matching against everything
already resolved. API spend goes to the most frequent names first.
Ingredients are then reduced to base identities: ionic salt and hydrate
suffixes are stripped (esters are not, since fluticasone propionate and
furoate are genuinely different actives). This mattered more than
expected: before the salt merge, warfarin's GI haemorrhage evidence was
split between WARFARIN and WARFARIN SODIUM, with only 24 of the reports
under the bare name; merged, the pair has 62 reports and its EBGM rises
from 12.6 to 21.0. The merge collapsed 829 duplicate ingredient
identities across the year. The
honest finding from the 2024 run: `prod_ai` alone covers over 99.9% of
suspect-drug mentions in modern quarters, so the waterfall is the safety
net for legacy AERS backfills rather than the daily workhorse. The 85%
coverage target is exceeded either way.

**MedDRA is licensed, so the SOC rollup is a curated seed.** FAERS reports
reactions as MedDRA preferred terms already; what a license buys is the
hierarchy. The repo ships a hand-curated PT-to-SOC seed for the ~330 most
frequently reported PTs (79% mention-weighted coverage on 2024
data), and everything else stays at PT level, uncolored, and is reported as
uncoded rather than guessed.

**DuckDB + Parquet locally, Postgres in deployment.** FAERS is append-only
quarterly batch data queried analytically, so the staging layer writes
Parquet partitions and registers DuckDB views over them: the whole pipeline
runs in CI with zero infrastructure. The dbt project (staging, intermediate,
marts, tests) runs against the same DuckDB file, and a mirror Postgres
schema plus Docker Compose stack exists for the warehouse deployment path.
The dbt contingency mart recomputes the 2x2 tables in pure SQL as an
independent check on the Python path.

**The pipeline runs itself in CI.** The `Pipeline` workflow downloads real
FAERS quarters onto the runner, runs the whole thing (transform, detect,
dbt build and test, figures, notebook execution), uploads the full scored
parquet as an artifact, and commits the small derived outputs back to the
repo. It is scheduled for the FDA's quarterly publication cadence.

## API

`uvicorn src.api.main:app` then see `/docs` for the OpenAPI UI.

| Endpoint | Description |
|---|---|
| `GET /api/v1/signals` | filter and paginate scored pairs (drug, event, SOC, method, sort) |
| `GET /api/v1/signals/{drug}/{event}` | every method's score + the 2x2 table for one pair |
| `GET /api/v1/drugs/{drug}/profile` | a drug's signal landscape and SOC breakdown |
| `GET /api/v1/cases/{drug}/{event}` | case-level drill-down, served from Parquet via DuckDB |
| `GET /api/v1/stats` | headline numbers from the last run |
| `GET /health` | liveness + whether results are loaded |

Signal results are served from memory; case drill-downs stream from
Parquet through DuckDB per request. Per-IP rate limiting via slowapi.

## Dashboard

`streamlit run src/dashboard/app.py`: a dark control-room UI with a signal
browser (filter by drug, event, method, report count), per-drug profiles
with a polar "safety fingerprint" glyph, pair-level drill-down to the 2x2
table and individual cases, and the methods reference.

## Notebooks

Five analysis notebooks, generated by `scripts/build_notebooks.py` so they
stay reviewable in diffs, executed against the real 2024 run:

1. [One year of FAERS](notebooks/01_faers_eda.ipynb) - volumes, top drugs
   and reactions, demographics, serious outcomes
2. [Normalization coverage](notebooks/02_normalization_coverage.ipynb) -
   how drug mentions resolve, and the prod_ai finding
3. [The signal landscape](notebooks/03_signal_landscape.ipynb) - signals by
   SOC, the strongest signals of 2024, volcano, positive controls
4. [NSAID case study](notebooks/04_case_study_nsaids.ipynb) - the class
   risk profile, with an MH-stratified confounding check on
   ibuprofen-GI haemorrhage
5. [Method comparison](notebooks/05_method_comparison.ipynb) - where the
   four methods agree, where they diverge, and shrinkage quantified by
   evidence size

## Running it

```bash
git clone https://github.com/Kenny0bi/adverse-event-pipeline.git
cd adverse-event-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# Full year, end to end (download ~250MB from the FDA; RxNorm needs no key)
python -m src.main run --start 2024Q1 --end 2024Q4

# Or stage by stage
python -m src.main download  --start 2024Q1 --end 2024Q1
python -m src.main transform --quarter 2024Q1
python -m src.main detect

# Serve
uvicorn src.api.main:app --reload         # API on :8000
streamlit run src/dashboard/app.py        # dashboard on :8501

# dbt models + tests against the staged DuckDB
cd dbt && dbt seed --profiles-dir . && dbt build --profiles-dir .

# Tests (unit math is verified against scalar references and scipy)
pytest tests/ -v
```

Docker path: `docker compose up` starts Postgres (schema auto-applied from
sql/schema/), the API, and the dashboard.

## Repository layout

```
src/
  extract/           FAERS download, parsing (legacy + modern), staging
  transform/         dedup, RxNorm normalization, MedDRA coding, orchestration
  signal_detection/  scalar reference methods, vectorized runner,
                     stratification, FDR correction
  validation/        quality gates + positive controls
  api/               FastAPI app, routes, models, DuckDB-backed drill-down
  dashboard/         Streamlit control room
  viz/               the design system (validated palette, plotly template)
dbt/                 DuckDB dbt project: staging views, dedup model,
                     contingency mart, data tests, MedDRA seed
notebooks/           five executed analyses (generated + run by scripts/)
scripts/             downloader, figure renderer, notebook builder
tests/               91 tests: unit math vs references, parser, dedup
                     regression, API integration
docs/                methods writeup, rendered figures, interactive HTML
```

## Honest limitations

FAERS is spontaneous reporting: no denominators, strong reporting biases,
indication confounding, and duplicates that survive any heuristic. A
disproportionality signal is a hypothesis generator, not evidence of
causation, and this project should be read as infrastructure for the
screening step that real pharmacovigilance teams follow with
pharmacoepidemiology. The MedDRA SOC layer covers the most-reported terms,
not the full licensed hierarchy, and legacy (pre-2012Q4) quarters are
supported by the parser but not included in the published run.

## References

Evans (2001), Rothman (2004), Bate et al. (1998), Noren et al. (2006),
DuMouchel (1999), Szarfman et al. (2002), Benjamini & Hochberg (1995),
Mantel & Haenszel (1959). Full citations in [docs/methods.md](docs/methods.md).

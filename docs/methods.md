# Signal detection methods

Everything in this pipeline reduces to one object: the 2x2 contingency table
for a drug D and an adverse event E, counted over deduplicated cases.

|              | event E | not E |
|--------------|---------|-------|
| **drug D**   | a       | b     |
| **not D**    | c       | d     |

`N = a+b+c+d` is the total case count, and `E[a] = (a+b)(a+c)/N` is how many
co-reports you would expect if D and E had nothing to do with each other.
Every method below is a different way of asking whether `a` is surprisingly
large relative to that expectation, and each brings a different failure mode
to the table. That is why the pipeline runs all four and treats their
consensus as the top evidence tier.

## PRR (Proportional Reporting Ratio)

```
PRR = (a / (a+b)) / (c / (c+d))
```

The share of drug D's reports that mention E, divided by the same share among
all other drugs. The MHRA's classical screen. The published decision rule
(Evans 2001): signal if PRR >= 2 and Yates chi-squared >= 4 and a >= 3.

95% CI on the log scale:

```
ln(PRR) +/- 1.96 * sqrt(1/a - 1/(a+b) + 1/c - 1/(c+d))
```

Weakness: with a = 3 and tiny expectation, PRR explodes. It has no memory of
how little evidence it is standing on beyond the crude N >= 3 floor.

## ROR (Reporting Odds Ratio)

```
ROR = (a*d) / (b*c)
```

The odds of event E given drug D versus the odds without D. Signal when the
95% CI lower bound exceeds 1:

```
ln(ROR) +/- 1.96 * sqrt(1/a + 1/b + 1/c + 1/d)
```

The odds formulation composes with logistic regression and Mantel-Haenszel
adjustment, which is why the stratified analyses in this pipeline use ROR.

## Yates chi-squared and FDR control

```
chi2 = N * (|ad - bc| - N/2)^2 / ((a+b)(c+d)(a+c)(b+d))
```

The continuity-corrected chi-squared test with 1 degree of freedom supplies a
p-value per pair. Screening every pair means hundreds of thousands of
simultaneous tests, so raw p-values are passed through Benjamini-Hochberg:
sort the m p-values, compute `p_(i) * m / i`, and enforce monotonicity from
the tail. Rejecting adjusted p < 0.05 bounds the expected false discovery
rate at 5%.

## BCPNN Information Component

```
IC = log2( P(D, E) / (P(D) * P(E)) )
```

The WHO Uppsala Monitoring Centre's Bayesian screen. Probabilities carry
Beta/Dirichlet priors (pseudo-count 0.5), and the posterior distribution of
IC follows the closed-form normal approximation of Noren et al. (2006). The
decision statistic is IC025, the 2.5th percentile of that posterior: signal
when IC025 > 0.

The prior means a pair seen 3 times with expectation 0.1 gets a wide
posterior straddling zero rather than an enormous point estimate: the
multiplicity control is built into the estimate itself.

## MGPS / EBGM

DuMouchel's empirical Bayes shrinkage, the method FDA runs internally.
The observed count is modeled as Poisson with rate `E * lambda`, and lambda
carries a two-component Gamma mixture prior:

```
lambda ~ w * Gamma(a1, b1) + (1-w) * Gamma(a2, b2)
```

The five hyperparameters are fitted by maximum likelihood on the marginal
negative-binomial likelihood of the entire observed database (vectorized in
this implementation; the fit runs over every pair at once). The posterior for
each pair is again a Gamma mixture, and:

- `EBGM = exp(E[ln lambda | data])`, the posterior geometric mean
- `EB05` = the posterior 5th percentile, found by vectorized bisection on the
  mixture CDF

Signal rule: EB05 >= 1 and EBGM >= 2 and a >= 3.

Because the prior is fitted to the whole database, EBGM asks "how surprising
is this pair, given how all pairs in FAERS actually behave" rather than
"how surprising is it in a vacuum." Small-count flukes get pulled hard
toward 1; the shrinkage-comet figure in the README is a direct picture of
that pull.

## Stratification and confounding

A crude table pools 8-year-olds with 80-year-olds. If a drug is prescribed
mostly to the elderly, it inherits the elderly's background event rates and
fake signals appear (channeling bias). For the strongest signals the pipeline
re-estimates the ROR within age-band x sex strata and pools with
Mantel-Haenszel:

```
OR_MH = sum_i(a_i * d_i / n_i) / sum_i(b_i * c_i / n_i)
```

with the Robins-Breslow-Greenland variance for the CI. A crude/adjusted ratio
far from 1 flags the pair as confounded by demographics; the screen's output
ships with the results.

## What none of this means

FAERS is spontaneous reporting: no denominators, reporting biases (media
attention, litigation, labeling), indication confounding, and duplicates that
survive any dedup heuristic. A disproportionality signal is a hypothesis
worth pharmacoepidemiologic follow-up, never evidence of causation. The
pipeline's own positive-control gate leans on this in reverse: pairs with
decades of established causality must reappear as signals, or the run fails.

## References

- Evans SJW, Waller PC, Davis S. Use of proportional reporting ratios (PRRs)
  for signal generation from spontaneous adverse drug reaction reports.
  Pharmacoepidemiol Drug Saf. 2001.
- Rothman KJ, Lanes S, Sacks ST. The reporting odds ratio and its advantages
  over the proportional reporting ratio. Pharmacoepidemiol Drug Saf. 2004.
- Bate A et al. A Bayesian neural network method for adverse drug reaction
  signal generation. Eur J Clin Pharmacol. 1998.
- Noren GN et al. Extending the methods used to screen the WHO drug safety
  database towards analysis of complex associations. Stat Med. 2006.
- DuMouchel W. Bayesian data mining in large frequency tables, with an
  application to the FDA spontaneous reporting system. Am Stat. 1999.
- Szarfman A, Machado SG, O'Neill RT. Use of screening algorithms and
  computer systems to efficiently signal higher-than-expected combinations
  of drugs and events in the US FDA's spontaneous reports database.
  Drug Saf. 2002.
- Benjamini Y, Hochberg Y. Controlling the false discovery rate. J R Stat
  Soc B. 1995.
- Mantel N, Haenszel W. Statistical aspects of the analysis of data from
  retrospective studies of disease. JNCI. 1959.

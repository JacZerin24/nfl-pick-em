# Is 75% attainable?

**A single exceptional year is possible. Consistently reaching 75% is unsupported by the evidence.** The data put a defensible market reference near two in three. They do not identify an immutable ceiling. The central challenge is finding enough underdogs that actually have a better than even chance conditional on new, timely information.

[Calculations](results.txt) · [Matched external forecasts](external.txt) · [Sources](03-evidence.md) · [Reproduction](REPRODUCE.md)

## Every season on one definition

Forecast every scheduled regular and postseason game, including neutral-site games. Ties have no outright winner and are reported separately. Cancellations are outside the played denominator. The main operational comparison remains regular season because the frozen model and grade script stop there. The combined series is essential for the broader goal. No postseason production forecast was invented.

I converted each American moneyline to a raw implied probability, normalized the two sides by their sum and picked the higher probability with home at equality. The historical final schedule file is a proxy for the market, not a verified last trade at a particular clock. The repository spread fallback was needed for 14 decisions in 2009 and one in 2017. From 2019 on all decisions had paired moneylines. The mean is the average probability assigned to the chosen side. Gap is the extra correct regular-season picks needed **that year**.

| Season | Regular season | Rate | Mean | Gap | Including playoffs | Rate |
|---|---:|---:|---:|---:|---:|---:|
| 2009 | 180/256 | 70.31% | 70.58% | 12 | 186/267 | 69.66% |
| 2010 | 169/256 | 66.02% | 66.04% | 23 | 175/267 | 65.54% |
| 2011 | 173/256 | 67.58% | 67.78% | 19 | 179/267 | 67.04% |
| 2012 | 164/255 | 64.31% | 66.26% | 28 | 172/266 | 64.66% |
| 2013 | 183/255 | 71.76% | 66.42% | 9 | 189/266 | 71.05% |
| 2014 | 169/255 | 66.27% | 66.63% | 23 | 177/266 | 66.54% |
| 2015 | 159/256 | 62.11% | 65.30% | 33 | 167/267 | 62.55% |
| 2016 | 164/254 | 64.57% | 64.45% | 27 | 173/265 | 65.28% |
| 2017 | 183/256 | 71.48% | 66.38% | 9 | 188/267 | 70.41% |
| 2018 | 168/254 | 66.14% | 66.91% | 23 | 174/265 | 65.66% |
| 2019 | 164/255 | 64.31% | 67.16% | 28 | 171/266 | 64.29% |
| 2020 | 173/255 | 67.84% | 66.95% | 19 | 181/268 | 67.54% |
| 2021 | 169/271 | 62.36% | 67.88% | 35 | 177/284 | 62.32% |
| 2022 | 176/269 | 65.43% | 65.28% | 26 | 185/282 | 65.60% |
| 2023 | 184/272 | 67.65% | 65.10% | 20 | 191/285 | 67.02% |
| 2024 | 195/272 | 71.69% | 65.32% | 9 | 202/285 | 70.88% |
| 2025 | 177/271 | 65.31% | 67.15% | 27 | 187/284 | 65.85% |

**2009–25** — Regular 2,950/4,418 (66.77%), 13 ties. Playoffs 124/199 (62.31%). Combined 3,074/4,617 (66.58%). Neither series reached 75% in any of 17 seasons. This is evidence about one baseline, not all possible predictors.

**2019–25** — Regular 1,238/1,865 (66.38%), six ties. Wilson 95% interval 64.20–68.49% if decisions are independent. A 50,000-draw whole-season bootstrap gives 64.40–68.56%, descriptive with just seven seasons. Picking by spread sign scored 1,239. Seven exactly equal moneylines produced two home wins, so even a seemingly innocuous tie convention matters. Playoffs 56/89, combined 1,294/1,954 (66.22%). Pooled 75% would need 1,399 regular wins or 1,466 combined. Meeting the regular target **every year** requires 164 net improvements distributed as above, versus 161 for the pooled target. The reported integrated 1,254 is 145 short of the pooled target.

## What would have to change?

Let D be the number of picks differing from the benchmark, W wins on those changes, B benchmark wins and N decisions. New wins equal **B + 2W − D**. To reach the target, W must be at least the ceiling of (D + ceiling(0.75N) − B)/2. The identity applies independently to the market and the incumbent. It also makes a proposed rule falsifiable before evaluation.

| Changes vs a 180/272 baseline | Required wins | Switch hit rate |
|---:|---:|---:|
| 20 | Impossible | Even perfect gives 200 |
| 24 | 24 | 100% |
| 30 | 27 | 90% |
| 40 | 32 | 80% |
| 60 | 42 | 70% |
| 80 | 52 | 65% |
| 100 | 62 | 62% |
| 120 | 72 | 60% |

The full 285-game illustration needs 214. Against 189, the gap is 25. With 60 switches that takes 43 wins. On the 1,865-game historical regular sample, the nfelo closing model disagreed only 76 times. Even perfect identification of which of those switches to accept would recover only its 41 beneficial changes. The 2026 incumbent has changed four of 221 decisions. Sparse overrides cannot carry this objective at ordinary base rates.

### Where the errors are

2019–25 regular seasons, intervals include the lower endpoint. Wilson intervals condition on fixed bins and assume independent games. They are descriptive, with no simultaneous coverage guarantee.

| Favorite | N | Mean forecast | Observed | Approx. 95% | Misses |
|---|---:|---:|---:|---:|---:|
| 50–52.5% | 111 | 51.3% | 45.0% | 36.1–54.3% | 61 |
| 52.5–55% | 133 | 53.6% | 52.6% | 44.2–60.9% | 63 |
| 55–60% | 352 | 57.6% | 60.2% | 55.0–65.2% | 140 |
| 60–65% | 347 | 62.5% | 59.4% | 54.1–64.4% | 141 |
| 65–70% | 262 | 67.7% | 66.0% | 60.1–71.5% | 89 |
| 70–75% | 251 | 72.5% | 75.3% | 69.6–80.2% | 62 |
| 75–80% | 216 | 77.4% | 80.1% | 74.3–84.9% | 43 |
| 80–90% | 177 | 84.4% | 84.7% | 78.7–89.3% | 27 |
| ≥90% | 16 | 91.3% | 93.8% | 71.7–98.9% | 1 |

Perfectly repairing every error below 52.5% while leaving other picks alone yields **69.65%**. Extending perfection to all games below 55% yields only **73.03%**. At least 37 more net wins would still be needed at 55% or stronger. Repairing only games below 60% would require 493/596 correct there (82.72%), versus 332 today. Conversely the ≥80% zone has only 28 misses to recover. The largest absolute reservoir is in the 55–65% bands. High error count is not evidence that those mistakes were avoidable.

The market mean of 66.395% implies approximately 627 misses, essentially the observed 627. The whole-season bootstrap interval for observed minus mean confidence spans −2.61 to +2.70 percentage points. Aggregate agreement can mask conditional miscalibration, and a calibrated 60% favorite should still lose 40 times per hundred. Brier .21055 and log loss .60839 measure probability quality. A monotone recalibration preserving 0.5 changes neither side nor accuracy. A 71.69% market year in 2024 actually had lower average favorite strength than the 62.36% year in 2021. Do not rank models from their unpaired annual totals.

## Limits and the meaning of consistency

If p is the true conditional home-win probability given all admissible information, the optimal expected accuracy is E[max(p,1−p)] = 0.5 + E|p−0.5|. The remaining expected error E[min(p,1−p)] is irreducible **for that information set**. Market calibration alone cannot estimate this error for a richer information set. If the market were conditionally sufficient, its mean confidence would approximate the ceiling. If some 55% favorites faced late news that genuinely moved their true chances to 40%, reversing them gains 0.20 expected correct per change. It would take 120 such opportunities to earn 24 wins in expectation. Merely shifting 70% to 60% improves a distribution estimate without creating a new winner.

An 8.62-point expected lift from the 2019–25 reference would require the average absolute deviation from even to increase from about .164 to .25 under a calibrated-market interpretation. More strongly, for each switch from a favorite of probability f to a dog whose true probability is q > .5, the gain over the old action is 2q−1. The signal must first overcome the market's margin above .5. Estimating this requires both the number and direction of conditional reversals.

| Assumed mean skill | ≥204/272 | ≥214/285 | Three consecutive 272-game successes |
|---:|---:|---:|---:|
| 66.38% | 0.13% | 0.09% | <0.001% |
| 67.24% | 0.33% | 0.24% | <0.001% |
| 70% | 3.98% | 3.35% | 0.006% |
| 72% | 15.03% | 13.63% | 0.34% |
| 74% | 38.33% | 36.64% | 5.63% |
| 75% | 53.25% | 51.82% | 15.10% |
| 77% | 80.49% | 79.99% | 52.15% |
| 78% | 89.62% | 89.46% | 71.98% |
| 80% | 98.17% | 98.21% | 94.60% |

These are exact binomial tails under **independent, identical decisions and independent seasons**, not promises. A 75% model succeeds five straight years only 4.28% of the time at N = 272. Inverting those tails, annual success probabilities of 80%, 90% and 95% need average skill near 76.96%, 78.05% and 78.94%. Use the actual N for ties.

Two checks illustrate model sensitivity. Convolving each year's de-vigged favorite probabilities as independent Bernoulli trials gives annual 75% probabilities of about 0.022% to 0.395% over 2019–25. This allows heterogeneous game difficulty but assumes correct prices and no dependence. In an illustrative beta-binomial model with shared seasonal skill and intraseason correlation just .005, the 66.38% case rises to 2.43% and the 78% case falls to 79.81%. The correlation is a stress assumption, not an estimate. Neither calculation measures a real ceiling.

## Error accounting

* **Proven data defects** require a preserved earlier observation, a verifiable discrepancy, and a correctly timed alternative. A stale pick can win. Count gains and losses symmetrically.
* **Potentially avoidable** means a frozen earlier-available alternative changed the side, with positive paired performance across future fixtures. Decompose into timing, source, modeling and operational delivery. Do not add overlapping wins.
* **Residual uncertainty** includes unforeseen injuries, turnovers, late scoring and ordinary game variance. A postgame story does not identify an irreducible error. Label individual cases unresolved unless there is admissible counterfactual evidence.

A sustained, independently replicated one-point gain is roughly 2.7 additional wins per 272 games. It would be valuable and still leave the central goal distant. Revisit plausibility only when observed switch volume, paired precision and full-season coverage jointly support a much larger improvement.

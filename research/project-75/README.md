# Project 75 | NFL winner forecasting

**Research review · 21 December 2026**  
[Start the next session](HANDOFF.md) · [Reproduce the findings](REPRODUCE.md)

## Decision

Preserve the 2026 model and its official record. Test whether **the same model issued later** produces better picks before investing in a more complex model. The strongest case for new research is the measurable difference between when entries are issued and when games lock. The size and direction of the benefit remain unknown.

A 75% season is a legitimate stretch target. **There is no defensible evidence here that a system can deliver it consistently.** Even an underlying 75% success rate would clear 204 of 272 in only about 53% of independent seasons. A roughly 78% underlying rate would be needed to clear that threshold nine seasons out of ten under the same assumptions.

| Evidence | Result | Confidence in interpretation |
|---|---|---|
| 2009–25 market proxy, including playoffs | 3,074/4,617, 66.58%. Zero of 17 seasons reached 75%. | Recomputed from a pinned final schedule. Exact price availability at lock is unknown. |
| 2019–25 regular-season market | 1,238/1,865, 66.38% | Reproduced. The spread proxy was one win better. |
| Historical integrated model | 1,254/1,865, 67.24% | Repository-reported. The full row ledger was unavailable. These seasons have been examined repeatedly. |
| Frozen 2026 decisions at the audit cut | 148–73 vs market 146–75. Two additional ties. | Replayed all 223 selections and grades from archives. Only four changed sides, three correct. |
| Remaining upside in 2026 | Best possible regular record 197/270, 72.96%, if all 49 remaining games are wins | The target is already mathematically out of reach. Preserve the evaluation through its scheduled end. |
| Late coverage | 37/223 selected forecasts inside 30 minutes. 193/223 had a later eligible multi-book observation. | A testable opportunity, not evidence those later prices won. |

The benchmark usually needs about **24 extra wins** to turn 180/272 into 204/272. That requires winning 42 of 60 changes or 52 of 80. Even perfectly correcting every market mistake below 55% confidence in 2019–25 would reach only 73.03%. A convincing method must find real probability reversals outside the closest games.

## Read in order

1. [Independent project audit](01-audit.md) covers production, workflows, 2026 verification, Tracks A–M, five draft PRs and a corrected Track E disagreement list.
2. [Market archive audit](01b-market-archive.md) documents 302 snapshots, 72 nonpregame event rows, fragmented identifiers and matched horizon coverage.
3. [Predictability and annual target](02-limits.md) gives annual results, favorite bins, attainable error counts, uncertainty, annual probabilities and dependence sensitivity.
4. [External evidence](03-evidence.md) compares published forecasts, replicated Elo and nfelo, opening and closing lines, and methods from other disciplines.
5. [Data inventory](03b-data.md) ranks 12 sources and identifies free, limited and commercial access. Public injury files now extend into 2026. Their historical release dates need special care.
6. [Experiment registry](04-registry.md) ranks 15 hypotheses with inputs, costs, controls, failure conditions and implementation sequence.
7. [Validation and promotion](05-validation.md) defines all-game evaluation, exact controls, multiplicity, power and future evidence.
8. [Reproduction](REPRODUCE.md) records pinned inputs, four diagnostic scripts and saved outputs.
9. [Handoff](HANDOFF.md) provides a short next-session assignment.

## First three experiments

| Priority | Question | Control |
|---|---|---|
| R01 | Does waiting from six hours to ten minutes before kickoff help? | Identical frozen logic and both contemporaneous market favorites |
| R02 | Does discounting stale or duplicated prices improve the chosen side? | Same clock and model, unfiltered book median and single feed |
| R03 | Does an unexpected inactive still matter after prices adjust? | Same-clock market plus movement, without the personnel surprise |

All are research proposals. No candidate was trained for deployment, no new strategy was scored against 2026, and no workflow or official archive was modified. Only future, sealed evidence can support a change.

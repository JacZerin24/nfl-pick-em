# Can the archive answer a late-information question?

[Audit](01-audit.md) · [Quote checks](books.txt) · [Window counts](results.txt) · [Collector](../../scripts/track_h_market_microstructure.py) · [Panel builder](../../scripts/track_h_market_archive.py)

**Yes for coverage and exploratory reconstruction. No clean same-minute challenger result is established.** No Track H forecast was compared to a 2026 outcome here. The five initial hypotheses and original definitions in [H](../../research/track_h_market_microstructure.md) remain intact. Keep their eventual report separate from new hypotheses.

## What survived verification

Across all 302 timestamped directories I recomputed 58,490 normalized bookmaker rows, including 10,116 without a valid two-sided probability, and 9,720 event medians. Using both moneyline prices, all probability values and missingness patterns matched within numerical tolerance. The 267 scheduled snapshots and 35 near-kick snapshots are an irregular sample of the market. I spot-checked the final raw response against normalized data. The bulk assertion starts from the normalized price columns. There was no replay of every raw payload.

| Potential error | Measured extent | Why it matters |
|---|---:|---|
| In-play contamination | 72 consensus observations with nonpositive provider lead | The collector can return started events. The season panel sorts and takes first/last without first enforcing the pregame window. A latest row can leak game state. |
| Event fragmentation | 7,890/9,720 rows have a synthetic odds ID. 223 provider events have more than one stored game ID. | The reference loader uses weekly latest files that can contain only a subset of games. [Normalization](../../scripts/track_h_market_core.py) falls back to an odds ID. A naive group-by can split one trajectory into two. |
| Suspect quote clocks | 31 negative ages, 248 ages above five minutes across all bookmaker rows | Collection time is assigned before the request, and the field is book-level. Small negative ages can arise in transit. Do not infer fraud or freshness from them. |
| Repeated information | Among 47,932 positive-lead, valid two-sided quotes, 397 repeat an event, snapshot, price pair and update time beyond the first. LowVig and BetOnline.ag match exactly 271 times in 3,499 co-observations. | A ten-book panel is not ten independent opinions. Equal prices are also possible by chance. Learn dependencies on prior dates, never infer ownership from this test. |
| Missing observations | 16 completed games have one production observation. Last eligible market observation is later than the graded pick for 193/223. | Latest vs latest bundles a timing change into a source change. A first-to-last price change may describe only part of a week. |

## Coverage before any outcome analysis

For diagnosis only, I mapped the 223 completed regular-season fixtures by ordered teams within six hours of the later scheduled kickoff. Each had one matched provider event. I required a usable median strictly before both provider and scheduled times. This retrospective mapping is an audit aid. An operational resolver must use schedule versions as received. Lead times below are relative to the later schedule file's time, even if it moved earlier.

| Last available at boundary | Games | Median lead | Median books | Missing stored production probability |
|---|---:|---:|---:|---:|
| ≥72 hours | 221 | 76.5 h | 10 | 135 |
| ≥24 hours | 223 | 27.3 h | 10 | 167 |
| Strictly before scheduled start | 223 | 98.9 min | 10 | 20 |
| At or before the selected pick's timestamp | 223 | 566.9 min | 10 | 163 |

Only **55/223** had their last eligible market observation within 30 minutes of kickoff. Only seven did so by the selected pick time. The archive has high event coverage but little synchronized near-start evidence. Latest eligible median for 10 games included at least one quote flagged stale by the archive. Neither a valid event nor a provider timestamp proves the response arrived before a given prediction deadline.

## How to build an admissible research view

1. Index every scheduled game independently of the odds response. Maintain an append-only mapping of provider event, ordered teams, kickoff revision and league ID. Quarantine ambiguous rematches and venue changes. Recheck every kickoff revision against the earlier deadline until verified.
2. Preserve request, response receipt, book update, market update, computation, commit and delivery timestamps in UTC. Use the later of received and published time for information eligibility. Exclude unresolved future clocks, live markets, suspended or one-sided prices and records with ambiguous IDs. Log every exclusion. Negative ages here were counted, not silently corrected.
3. Deduplicate by event, book, market and quote version. Use one complete two-way observation per book per cutoff. Test synchronization with simulated delays. Treat unchanged quotes as potentially current only when source heartbeat and policy permit.
4. Reconstruct production from immutable per-game rows as of each cutoff. Do not rely on an embedded production probability that has no matching production timestamp. Version all lookups. No forward fills from later times.
5. Preserve H's descriptive window-specific missingness. For any new all-game challenger, pre-issue a fallback and retain its pick in the denominator during outages. Compare late versus early under identical logic, then different logic at identical clocks. The original official series remains a separate, fixed operational benchmark.
6. Measure p50/p90 receipt lag, age, usable books, response failure, event uniqueness, quote changes and cutoff coverage by weekday and kickoff cluster. Stop at data quality if the necessary observations are absent. No production edits or backfills.

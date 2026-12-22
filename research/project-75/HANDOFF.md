# Project 75 | Next session

Repository [JacZerin24/nfl-pick-em](https://github.com/JacZerin24/nfl-pick-em) · branch `research/project-75-audit-20261221` · folder `research/project-75` · audited main `3cec55fb8bac0c278ac9d00bf881c1fbe28082cc`.

**Goal.** One winner pick per game, locked individually before kickoff. Entire regular season plus postseason, with separate reporting. No ATS, betting return or selected-game success criterion.

**State.** Audited through 223 completed 2026 games. Frozen 148–73 vs 146–75, two ties. No possible 75% regular finish. Historical market 66.38% in 2019–25 and reported integrated 67.24% on reused games. No verified annual 75% system. Track E's aggregate survives but the six game IDs in its report do not. Public injuries have newer release assets. No new policies have been scored on 2026.

**Guardrails.** Leave main, operational jobs, model, predictions, archives and original B/H hypotheses alone. No retroactive tuning or score-based model choice from 2026. Use synthetic or outcome-blind inputs for the next task. Read [audit](01-audit.md), [clock issues](01b-market-archive.md), [registry](04-registry.md) and [protocol](05-validation.md).

## Suggested next assignment

> On a new research-only branch from the Project 75 audit, design and implement a minimal offline data-quality harness for R01–R03. Start with one row per fixture and a versioned mapping of odds event IDs to scheduled game IDs. Use synthetic fixtures first. Check rescheduling, nonpositive lead times, receipt after lock, future book updates, stale and duplicated quotes, exact thresholds, missing data, simultaneous games and fallback coverage. Reproduce the published audit counts using the pinned inputs. Do not fit any model, run live jobs, call paid APIs, score new 2026 strategies, change operations or merge. Return tests, coverage by cutoff, discrepancies and a go/no-go memo for prospective timestamp collection.

Then isolate the T−360 versus T−10 frozen clone, compare age-filtered consensus with raw median and single-feed controls at a shared clock, and collect official personnel surprise timing. Capture external forecast vintages in parallel only when separately authorized. If a pilot lacks legitimate event-time training data, designate a full future development period before independent confirmation.

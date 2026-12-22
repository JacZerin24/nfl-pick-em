# Independent audit of NFL Pick'em

**Decision on 21 December 2026, Central time** — Keep the entire prospective system frozen. The largest demonstrated weakness is the gap between the information available at the chosen entry and the information allowed by the league. Whether closing that gap improves accuracy is still an open question.

[Audit commit](https://github.com/JacZerin24/nfl-pick-em/tree/3cec55fb8bac0c278ac9d00bf881c1fbe28082cc) · [verification output](results.txt) · [replication guide](REPRODUCE.md) · [prospective protocol](05-validation.md)

## What is actually running

The [README](../../README.md) describes a much broader ambition than the [live implementation](../../scripts/fast_operational_pickem.py). The production object is a decision rule with several component probabilities. The archive does not supply one calibrated probability for its final side. Do not score the residual, a specialist, or the market as if it were that missing probability.

1. [Phase 1](../../scripts/phase1_backtest.py) uses regular-season schedule fields, de-vigged American prices, Elo updated after the game, and shifted rolling team statistics from play-by-play. On missing paired prices the home prior is logistic(spread / 6.5), then 0.5. Home wins a market dead heat. Tied game results have a missing binary label. Elo, regularized logistic, CatBoost and a fixed blend were compared. The stacker, calibrated market, threshold searches, true-upset policies and exploratory Phase 2 QB, injury, weather and alternate selector scripts are evidence of a substantial search space. Their existence does not establish an independently validated gain.
2. [Residual](../../scripts/phase1_market_residual.py) fits a penalized correction to the market logit from base-model logit differences and their average. Training on historical out-of-fold predictions and selecting the penalty in expanding earlier seasons are sound features. The mean column is a linear combination of the others. Ridge makes the fit possible but individual coefficients are not distinct sources of signal. The exported penalty is 1,000. A fixed penalty on **summed** loss weakens relative to the data as history grows.
3. [Specialists](../../scripts/phase2_upset_consensus.py) target the underdog using team matchups and explosive/variance statistics. Four pairings were ranked on 2016–18 by net wins, then hit rate and volume. A shared market and overlapping inputs make their errors correlated. Two votes do not constitute independent evidence.
4. [Export](../../scripts/build_frozen_artifacts.py) fits through 2025, with historical inputs starting in 2009 and out-of-fold predictions from 2016. [Manifest](../../frozen_artifacts/prospective-v1-frozen-2025/manifest.json) identifies build source 00156be2 and Python 3.11.16. I verified all eight file hashes, including both CatBoost exports, and matched the manifest digest on all 223 graded rows. The fast runner refreshes schedule, Elo and available current-season play history. Weights stay fixed while inputs evolve.

| Favorite probability f | Frozen action |
|---|---|
| 0.500 ≤ f < 0.525 | Pick home if the residual home probability is at least 0.5, else away |
| 0.525 ≤ f < 0.800 | Switch only if both matchup logistic and variance CatBoost give the dog at least 0.5 |
| f ≥ 0.800 | Follow the market |

The actual comparisons include equality at 0.5 even where prose says greater than. Replaying these comparisons from archived component values reproduced the recorded decisions. This checks decision logic and input consistency at that layer. It does not reconstruct all features from their original provider responses.

## Independent prospective check

The [scoreboard](../../live_archive/2026/season_summary.md) is a snapshot, through 223 completed games including two ties. No new strategy was scored on 2026. I selected rows from all **94** timestamped pick files (691 forecast rows), preferring the latest pre-kick official role and using the newest pre-kick observation otherwise. I matched selected paths, winners, market sides and correctness against the graded file and cross-checked outcomes and game coverage with separately pinned nflverse data. Both pipelines use the same upstream family. This is an independent calculation, not a second independent official results provider.

| Check | Result | Consequence |
|---|---|---|
| Model vs market | 148–73 (66.97%) vs 146–75 (66.06%) | Only four disagreements, 3–1. Two-sided exact paired p = 0.625 under independent signs. The other 217 decisions are identical. |
| Close decisions | Nine aligned, two changed, both changes correct | +2 is a tiny sample. Two true-upset calls split 1–1. |
| Selected entries | 192 FINAL_ENTRY including the two ties, 14 UPDATE, 16 EARLY_LOOK, one MANUAL_UPDATE | 190/221 decisions used an official role. The 31 remaining decisions are valid under the existing rule but differ in freshness. |
| Deadline | 36/223 within 15 minutes, 37 within 30, 55 within 90 | Median FINAL_ENTRY was 164.48 minutes early. EARLY_LOOK median was 8,105 minutes early. Week 14 alone used 10 EARLY_LOOK picks. |
| Persistence | Each of 94 files had one path-history commit at audit time. Minimum selected commit lead 7.18 minutes | No observed post-deadline selected commit against the pinned schedule. Git commit time cannot prove user receipt, league submission or actual snap time. |
| Time revisions | LV–SF W9, JAX–NYG and PIT–PHI W11 have different archived and later scheduled times | All selected picks precede both times. Use versioned kickoff records and check actual start before certifying. Seven games in the panel had multiple official rows. |

**The 2026 regular-season target is already out of reach.** Even 49 more wins give 197/270 = 72.96% if there are no further ties. Adding 13 perfect postseason picks hypothetically gives 210/283 = 74.20%. The operational grader is regular-season only. None of this justifies modifying the remaining forecasts.

### Why the time gap exists

The [day-of workflow](../../.github/workflows/live-2026-pickem.yml) intentionally assigns FINAL_ENTRY to a 24-hour horizon on morning runs. Routine updates skip existing official picks. [The controller](../../scripts/entry_controller.py) looks for the earliest eligible cluster, discards already-official IDs and may return without checking the next cluster. [The T−12/T−5 workflow](../../.github/workflows/final-entry-2026.yml) is therefore a safety net. Reading [the fast-runner note](../../docs/FAST_LIVE_FINAL_ENTRY.md) alone would overstate final-minute coverage. The morning design may be appropriate for a person submitting picks early. Its accuracy cost or benefit is unknown. Official roles can be written more than once because only routine roles are excluded by the runner. The [grader](../../scripts/grade_live_pickem.py) prefers the latest eligible official row. [Pages](../../scripts/build_pages_data.py) also prefers official snapshots. Neither is a receipt from the pick'em platform.

## Historical evidence and implementation risks

**Replicated.** The 2016–25 regular-season favorite won 1,753/2,629. The 2019–25 favorite won 1,238/1,865, Brier 0.210547 and natural-log loss 0.608393. Every annual 2019–25 favorite count agrees with Track D. See [limits](02-limits.md). These are **schedule-price proxies**. A final data file does not prove when a particular quote was visible.

**Reported only.** [Track G](../../research/track_g_dynamic_strength_score_distribution.md) reports 1,254/1,865 for the integrated reconstruction, +16 or 0.858 percentage points. The full historical prediction ledger is absent from this tree. A query for Actions artifacts named `phase3-integrated-results` returned zero at audit time. [The workflow](../../.github/workflows/phase3-integrated-strategy.yml) specifies 30 days of retention. I did not refit the full multi-season PBP ensemble or verify that +16 row by row. No paired interval for the exact incumbent can be inferred from its aggregate count alone.

| Priority | Finding | Required check in isolated research |
|---|---|---|
| Critical | [Phase 3](../../scripts/phase3_integrated_strategy.py) uses the residual on **all** non-consensus games. Live uses it only below .525. [Track G integration](../../scripts/track_g_integrated_test.py) reports zero historical reconstruction differences. | Require equality on every row, including synthetic 0.525 and 0.800 cases and a residual crossing outside the close zone. Historical coincidence does not make the functions equivalent. |
| Critical | [Consensus join](../../scripts/phase2_upset_consensus.py) uses an inner merge. Phase 3 left-merges and fills missing calls with false. Grading inner-joins completed games. | Start from the full schedule. Assert unique keys, exact eligible sets, and no unexplained defaults. Current scoreboard coverage passed. |
| High | Weekly schedule prices, actual starters, final injury reports, observed weather, retrospective player assignments and revised EPA data lack uniform release timestamps. | Snapshot every source and revision, simulate ingestion lag and exclude unprovable information from confirmatory work. Final-market historical tests cannot establish a morning information edge. |
| High | [Live rolling state](../../scripts/live_pickem.py) drops missing values before taking the last w. Historical Phase 1 and [variance](../../scripts/phase2_upset_variance.py) shift and roll over w rows. | A missing metric can reach farther back live. Test with a missing third observation, a bye, postseason rows, relocated franchises and a postponed game. No measured 2026 pick impact is claimed. |
| High | The fast runner stamps time before data retrieval and loads schedules more than once. The controller check looks for role membership. | Save source response, feature-ready, prediction and publish times separately. Verify each accepted game, role, hash, deadline and receipt. A supplied as-of argument cannot turn a current fetch into a time machine. |
| High | The same seasons have been repeatedly reviewed across experiments. Some grids were expanded after inspection. The standard Phase 3 bootstrap samples games independently. | Historical comparisons are developmental. Retain all tried specifications and model-selection decisions. Resample paired time blocks and report whole-season sensitivity. Bootstrap win fractions are not posterior probabilities. |
| Medium | The [validation plan](../../docs/VALIDATION.md) is stronger than many delivered tests. Dependencies use lower bounds, workflow artifacts expire and component scores do not define the final-pick probability. | Retain locks, source versions, raw-input hashes and per-game outputs. Maintain separate accuracy and probability scorecards. |

## Track-by-track disposition

Numbers below are from the linked reports unless explicitly replicated. A negative result retires the tested specification. It does not disprove every version of its mechanism. No historical track earns promotion.

| Track | Test, comparator and result | Judgment |
|---|---|---|
| [A](../../research/track_a_qb_starter_change.md) | Actual starter oracle, 2016–25. All-game version −4 vs market. Starter-change-only version 314 vs 324 on 468, 20–30 on switches. | Retire generic starter change. Oracle identity is hindsight and this model is no mathematical upper bound. Test surprise timing separately. |
| [B](../../research/track_b_line_movement.md) | Prospective single-feed observations. 16 of 223 completed games had just one snapshot. 193 had changing probabilities, eight changed favorite. | First seen is not necessarily open. Last seen is not necessarily close. Collection evidence only. |
| [C](../../research/track_c_player_value_injuries.md) | 2019–24, 1,594. Rich replacement model −11 vs market. Simpler broad ridge +14, 36–22 on switches, nominal exact p ≈ .087 and reported 95% bootstrap interval −0.063 to +1.819 pp. | Best football lead for a new timing test. Secondary result, uncertain timestamps and multiple searches. Missing reports can become zero burden. |
| [D](../../research/track_d_weather_interactions.md) | 1,865. Generic +4, interactions +7 vs market, only +3 vs generic. Brier .210727 and log loss .608711 both worse than market. | Observed conditions are not forecast vintages. Separate roof and wind forecast changes from routine weather. |
| [E](../../research/track_e_travel_body_clock.md) | Original +9, then +4 with wider penalty grid. **Replayed** both grids. Both final specifications changed the same six equal-price picks, 5–1. | Historical game list fails verification. No evidence for travel skill beyond a tie-break. Details below. |
| [F](../../research/track_f_player_level_matchups.md) | 915 eligible games in 2022–25. Existing consensus 610, market 608. All-player replacement lost five vs existing. Continuity alone improved a weaker standalone model but its consensus scored 606. | Retire these proxy enhancements. A better component need not improve the joint rule. |
| [G](../../research/track_g_dynamic_strength_score_distribution.md) | 1,865. Pure latent scores −80 then −71 vs market. Anchored score +1 on nine disagreements. Four integrations −5 to −8 vs incumbent. | Strong negative evidence for the standalone state design. Shrunk score model has little influence. A distinct possession-distribution hypothesis needs ablation. |
| [H](../../research/track_h_market_microstructure.md) | Cross-book median, dispersion, reference gap, production divergence and convergence. H1–H5 are existing questions. | Preserve original evaluation windows and report deficiencies. New same-clock designs need their own prospective record. |

### Open draft PRs

All five were open drafts at inspection. I read their protocols, implementation, workflow and test files at the heads listed in [reproduction notes](REPRODUCE.md). The results below are draft-reported, not fresh runs. PR numbers are not alphabetical. The proposed registry in #14 uses M for a different idea than the implemented #18.

| PR | Finding | What it rules out |
|---|---|---|
| [#14 I](https://github.com/JacZerin24/nfl-pick-em/pull/14) | 2019–24 market 1,061, broad 1,074, position and interaction 1,056 each. Interaction changed 26, split 13–13. | No added group-level exposure effect. I adds home/away report-presence flags to the broad control. C uses the logit and broad differences. Treat 1,074 and 1,075 as different runs until reconciled. |
| [#16 J](https://github.com/JacZerin24/nfl-pick-em/pull/16) | Control 1,245 vs market 1,238. Slot, history, interaction, combined lost 7, 9, 5, 7 vs control. | No generic slot weight. Broadcast selection and flex provenance remain different questions. Control is not production. |
| [#15 K](https://github.com/JacZerin24/nfl-pick-em/pull/15) | Numerical core 1,238. Situational +1, opponent +0, products +2 on two changes, combined +0. | Simple prior-opponent correction and products add little. Two wins yield two-sided p = .50. |
| [#17 L](https://github.com/JacZerin24/nfl-pick-em/pull/17) | 453 midrange games, 2024–25. Market 302, full-history consensus 306, same-era 304, scheme interactions 308. Against full history 5–3, p = .727. Standalone Brier .236 vs .222. | Weak research lead only. Match training history, isolate charting and use live release lags. Six successful calls are not an all-game result. |
| [#18 M](https://github.com/JacZerin24/nfl-pick-em/pull/18) | Same 453 games. Full history 306, same-era control 308, enhanced 307. Explicit interactions changed zero vs main effects. | No demonstrated incremental coverage skill. Chart labels and release delays matter. Participation does not identify a named defender assignment. |

### Two forensic findings

**Track E.** [Schedule-only rerun](travel.txt) reproduced both the original 14–5 and the extended 5–1. None of the six named games in the original explanatory table had a 50% home price in the pinned data. Arizona at Cincinnati in 2025 also has the opposite winner in that table. The replicated extended disagreements are SEA–PHI (2019 W12), CIN–TEN (2022 W12), IND–HOU and LAC–MIN (2023 W2–3), CIN–LAC (2024 W11), PHI–GB (2025 W10). All moved from exactly 0.5 to just below it. The overall recommendation stands. The original cause of the ID discrepancy is unresolved. Generate future example tables from keyed outputs and fail on mismatched scores.

**Injury availability.** The project statement that public injuries stop after 2024 is stale. The [nflverse release](https://github.com/nflverse/nflverse-data/releases/tag/injuries) lists 2025 and 2026 CSV assets. [Captured metadata](injury_assets.json) dates the 2025 asset to September 2026. This is evidence of backfill risk. Asset existence does not establish identical schemas, complete weekly coverage or individual publication times. Audit before use.

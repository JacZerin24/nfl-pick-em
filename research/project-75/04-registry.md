# Ranked experiment registry and roadmap

**All entries are proposals. No candidate has been fit, scored on 2026, approved or deployed.** [Data sources](03b-data.md) are numbered D1–D12. [Validation](05-validation.md) applies to every entry, including those with narrow mechanisms. Every challenger issues an all-game policy with a frozen fallback. Conditional statistics diagnose a mechanism, never replace the main result.

## Ranking

Scores are decision judgments, not measured lift. I = information gained even from a null result, P = plausible winner impact, F = feasible data and implementation, E = economy, N = independence from previous work. Each is 1–5, higher better. Weighted points = 6I + 5P + 4F + 2E + 3N. Ties favor fewer new dependencies. The cost estimates are planning ranges for one person after common infrastructure, not quotations. CPU is approximate local compute per exploratory pass, excluding downloads. **Potential** is conditional arithmetic, not a prior guarantee. As a scale, a 60% switch success rate on ten changes adds two expected wins, while 50% adds zero. Negative returns are possible for every experiment.

| Rank | ID and question | I/P/F/E/N | Points | Order |
|---:|---|---|---:|---|
| 1 | R01 Does the same model benefit from a later deadline? | 5/4/5/5/5 | 95 | First |
| 2 | R02 Does a fresh, nonduplicative price consensus improve decisions? | 5/4/4/5/4 | 88 | First |
| 3 | R03 Does a surprise absence retain value after repricing? | 5/4/3/4/4 | 82 | First |
| 4 | R04 Do external models contribute independent side information? | 4/3/4/5/4 | 77 | Next |
| 5 | R05 Does the spread identify a stale moneyline? | 4/3/4/4/4 | 75 | Next |
| 6 | R06 Does a change in team regime invalidate historical windows? | 4/3/4/4/3 | 72 | Next |
| 7 | R07 Are feed leaders useful across sports? | 4/3/3/3/5 | 72 | After R02 |
| 8 | R08 Does externally verified starter usage change incentives? | 4/3/3/3/4 | 69 | Collect first |
| 9 | R09 Can factual text extraction beat structured feeds? | 4/3/2/3/5 | 68 | After R03 |
| 10 | R10 Does a regime-specific ensemble generalize? | 4/3/3/3/3 | 66 | After components |
| 11 | R11 Do forecast changes add more than observed weather proxies? | 3/2/4/3/4 | 62 | Opportunistic |
| 12 | R12 Do possession tails matter at fixed margin and total? | 4/2/3/2/4 | 62 | Research only |
| 13 | R13 Does uncertain player replacement improve a team prior? | 4/3/2/2/3 | 60 | After R03 |
| 14 | R14 Can tracking-derived roles transfer to accessible data? | 4/2/1/1/4 | 52 | Conditional |
| 15 | R15 Can an independent exchange add price discovery? | 3/2/2/2/4 | 52 | Conditional |

R01–R03 are the recommended first three. A small team should build one event ledger and three isolated comparisons, rather than combining them into a single opaque challenger. The three can share data capture while keeping decisions independent. No purchase is necessary to begin. Start R04 collection early because old public forecasts cannot be reliably reconstructed later.

### Decision rules shared by every experiment

“Advance” below means eligible to enter a fresh prospective test. It requires the row-specific condition, no evidence of unavailable features, and the development screen in [the protocol](05-validation.md). “Stop” retires that configuration. Inconclusive results stay archived with no promotion. **Actual promotion for every row requires the full independent gate in section 5 of that protocol.** If a row proposes a diagnostic surrogate, improvement on that surrogate alone can never qualify a winner policy. Every counted variant includes its preprocessing, tuning, threshold and fallback.

## First three implementation briefs

### R01 · Separate time from model quality

**Hypothesis and prior work.** Morning entries can miss actionable changes. Tracks B and H measure movement and the current controller provides fallback coverage. Neither isolates a fixed model at two synchronized deadlines. The median official-role pick was more than two hours early.

**Inputs and cost.** D1–D2, existing history for clock audits only, new scheduled receipts for a true comparison. Free if isolated public feeds suffice. Estimate 2–4 days and less than one CPU-hour per weekly replay after setup. Major uncertainty is reliable delivery. Even 10 changes at 60% yield only two extra wins.

**Design.** On a future season, record the identical frozen package at T−360 and T−10 for each game. Start retrieval early enough to seal by each cutoff. Use a pre-issued T−24h baseline for outages and a standing earlier valid fallback if the game is scheduled late. Carry the last valid early decision forward on a late failure. No revision after lock. Archive the contemporaneous market at both times, plus the operational pick from the unmodified system. Decompose the total late effect into market-only changes and model response using a predeclared extra replay that changes only the market input bundle. Keep the latter diagnostic. Validate all kickoff types, simultaneous clusters, schedule changes, and clock drift with synthetic outages. A live clock argument on today's data is not historical replay.

**Advance/stop.** Advance the late schedule if ≥95% of games have working paired scheduled captures in an outcome-blind pilot, every game has a sealed forecast, and source and timing checks are clean. Evaluate the policy against the early clone and official policy. Stop the scheduling claim for unresolvable deadline violations or if the paired upper bound is below the minimum useful gain. A positive total caused solely by the market is a timing benefit, not model skill.

### R02 · Build a quote consensus that discounts synchronized duplicates

**Hypothesis and prior work.** At a shared time, multiple copies of the same stale price can dominate a median. H1–H5 already cover medians, dispersion, reference gaps and movement. The new test isolates quote age and copied observations relative to that existing median.

**Inputs and cost.** D1–D3. Historical 2026 archive for schema and coverage only, future live captures required. Optional paid historical snapshots for development, no need to buy initially. Estimate 3–5 days, under two CPU-hours. Twenty changes at 55% would add two wins. With few changes the value may be calibration only.

**Design.** At T−10 use one last eligible, two-sided, unsuspended moneyline per book. Freeze an initial maximum age of 300 seconds, reject future timestamps, require three distinct quote groups, and collapse exact price-pair plus update-time duplicates to one vote. Take the median de-vigged home probability. Compare with the raw H median at that same receipt, a fresh-only median, and the single production market. The primary policy changes only the underlying market input of the frozen clone, retaining its original decision logic and same-clock schedule spread and total. Recompute every downstream market feature. Reference book vs non-reference, quote leader and power-vs-proportional de-vig are diagnostics. Log contrary spread signals. Missing quorum invokes the unchanged same-clock clone.

**Advance/stop.** Require a reproducible raw median, ≥90% fresh quorum coverage and zero unresolved joins for accepted rows. Advance only a preselected policy with positive net versus both raw-median clone and incumbent in development, or directly lock a feasibility-only pilot with no claimed edge. Stop if the result depends on invalid clocks, one source outage or post-cutoff quotes. Do not optimize the age threshold on prospective labels.

### R03 · Test the residual impact of official personnel news

**Hypothesis and prior work.** Prior-role-weighted absences that were unexpected at T−120 may matter even after observing the T−10 market. Track A uses realized starters, C and I use weekly final reports, and #14 proposed news timing. The distinct comparison is the **surprise relative to the last forecast of availability**, net of observed market response.

**Inputs and cost.** D2–D5. Weekly archives through 2024 and later release files can prototype a role model. Only first-seen live announcements qualify as events. Start with manual official-source checks. Estimate 5–10 days plus weekly review and 1–4 CPU-hours. Ten affected flips at 60% yield two wins. A commercial roster feed is optional only if coverage fails.

**Design.** Freeze a pre-news inactive probability for each expected contributor using prior designations and role only. Compute a signed team difference of (confirmed inactive − prior probability) times trailing participation share, with a pre-specified QB indicator. Include the full roster denominator, including expected actives. Log the previous eligible price, arrival time, first later independent quote and T−10 price. Compare equal-clock market-only, market plus movement, and movement plus surprise using a strongly shrunk logistic offset. Count novel information once. If fitting lacks event-time data, collect a full development season first. Include no-news matched clocks, duplicated reports and date-shuffled historical events as negative controls. Estimate conditional predictive value, not a causal injury effect.

**Advance/stop.** Require ≥95% verified game-level status coverage and ≥95% player-ID linkage among relevant announcements, no use of target-game snaps, and improved held-forward log loss and positive all-game net over the movement-only control before independent confirmation. Stop if the effect disappears at T−10, only hindsight announcements work, or shuffled alerts perform similarly. Treat earlier price movement as a forecast of news, not a second injury shock.

## Remaining registry

### R04 · Orthogonal external forecast pool

* **Mechanism and novelty.** Remove the shared market projection before pooling unrelated errors. Phase 1 stacked internal models. nfelo's closing series gained only six historically and the separate weekly archive is incomplete.
* **Inputs and cost.** D2, D6. Historical 538 for a transparent baseline, nfelo for development, future timestamped public forecasts. Free subject to terms. 3–6 days, <2 CPU-hours. Ten changes at 55% give one win.
* **Test and decision.** Group by market dependence. Project each model logit onto the time-matched market using training folds only. Compare equal-family residual weights with a single shrunken coefficient against each source and the incumbent. Require at least two distinct families with ≥90% timestamped coverage, incremental net and lower log loss over equal weights. Retire if revisions, a single model, or one season explain the gain. Never impute an earlier forecast from an updated archive.

### R05 · Cross-market pricing inconsistency

* **Mechanism and novelty.** A simultaneous spread and total can flag a stale outright price. G used a generic score anchor. H measures dispersion. This tests asynchronous instruments within one book.
* **Inputs and cost.** D1–D3, historical scheduled full snapshots where available. H near-kick moneyline-only rows are insufficient. Capture synchronized triples prospectively. 3–5 days, 1–3 CPU-hours, potentially paid history. Fifteen changes at 60% imply three wins.
* **Test and decision.** Fit a monotone prior-season margin-to-win map conditional on total and key numbers. Use only quotes verified at a common time. Add the cross-market discrepancy to an equally fresh moneyline control. Advance with ≥80% triple coverage and positive all-game lift over both R02 and the control. Stop if simultaneous quotes erase the effect or a later spread leaked into an earlier prediction.

### R06 · Change points and stale team history

* **Mechanism and novelty.** QB, coaching or scheme transitions can invalidate long windows. M's shorter team-only control outperformed its coverage features. G used evolving team strength without verified personnel-triggered resets.
* **Inputs and cost.** D2, D4–D5. Historical roster and coaching records require first-availability checks, future transaction log needed. 4–7 days, 2–6 CPU-hours. Ten changes at 55% give one win.
* **Test and decision.** Compare fixed decay against partial shrinkage toward a league prior at preannounced transitions, with an equal-history no-reset control. Validate by entire transition episodes and seasons. Require positive net over both controls and stable probability scores excluding each transition year. Stop on post-hoc change points or if shortening all windows does equally well.

### R07 · Transfer price dynamics across sports

* **Mechanism and novelty.** Shared feed latency or price copying may transfer even when football scoring cannot. H does not estimate cross-sport lead–lag relationships.
* **Inputs and cost.** D3, D12. Matched historical or prospectively logged quotes from NFL and another liquid two-outcome league. Quota or paid access likely. 5–10 days, 3–10 CPU-hours. Value is mostly information about reliability.
* **Test and decision.** Learn a book's probability of leading the next independent quote on earlier non-NFL dates. Freeze that prior, compare with NFL-only weighting and uniform R02. Normalize by clock and market state. Require transfer improvement on hidden NFL quote moves and paired winner lift. Stop on negative transfer, vendor changes or proxy-only gains. Never train on simultaneous future quotes from another league.

### R08 · Announced usage limits and incentives

* **Mechanism and novelty.** A nominal starter may play little when playoff positions are fixed. A's historical starter and F's rolling personnel measures omit expected playing time.
* **Inputs and cost.** D2, D4–D5, D9. Reconstruct standings from completed games only. Historical usage promises scarce, so collect future official confirmations. 4–7 days, <2 CPU-hours. Rare, probably fewer than a handful of changes annually.
* **Test and decision.** Compare verified limits plus pregame scenario probabilities to standings-only and injury-only controls. Recompute only after earlier games finish and before the target kickoff. Require more than one independent season of eligible announcements and positive incremental full-slate net. Stop if driven by a single Week 18 or realized snap shares. Use priors on missing reports.

### R09 · Factual text extraction

* **Mechanism and novelty.** Beat reports may signal a limitation before a formal designation. Extend R03 beyond structured reports without letting a language model select winners from memory.
* **Inputs and cost.** D4, D9. Timestamped unedited copies or hashes and rights required. 5–12 days plus human annotation, CPU or metered inference. Low expected direct value until extraction quality is proven.
* **Test and decision.** Lock model version and prompt, blind outcomes and score only player, status, source, certainty and time. Compare with keyword rules and R03. Require ≥95% held-forward event precision, ≥80% recall on a preregistered double-coded sample and positive incremental net over structured events. Stop for post-event text, duplicate-source inflation or no lead time. Log all failed extractions.

### R10 · Regime-specific residual ensemble

* **Mechanism and novelty.** Reliability may depend on quote dispersion and confirmed personnel uncertainty. Earlier stacking did not fit this synchronized regime comparison.
* **Inputs and cost.** Prospective R01–R04 out-of-fold records. Existing historical series are incomplete. 4–8 days, 2–5 CPU-hours after collection. Ten changes at 60% give two wins.
* **Test and decision.** Predefine two continuous moderators, shrink interactions toward common nonnegative weights and compare with static and equal-weight pools. No target-season tuning. Advance only if both static controls lose on net and log loss and results survive removal of the largest regime. Retire if cell sparsity drives unstable weights or if the static pool is equivalent.

### R11 · Forecast revisions and stadium exposure

* **Mechanism and novelty.** Wind-component forecast surprises and verified roof changes could alter passing efficiency after early prices. D used historical observed conditions. #14 proposed weather updates.
* **Inputs and cost.** D3, D5, D8. Forecast archives plus future roof and receipt logs. Public, 4–8 days, 3–10 CPU-hours with point extraction. Small pool of changed sides.
* **Test and decision.** Compare a frozen T−24h to T−120-minute wind-component revision interacted with prior pass reliance, relative to a weather-main-effect control and current market. Use closed roofs as negative controls. Require log-loss and decision gains over both and no comparable closed-roof effect. Stop for revised observations, roof hindsight or a single storm driving the result.

### R12 · Possession-level distribution residuals

* **Mechanism and novelty.** Equal market margins and totals may conceal different pace and tail risk. G's state/score formulation did not explicitly simulate coupled drives.
* **Inputs and cost.** D2, D5. Historical and live lagged PBP. Public, 10–20 days, 10–60 CPU-hours. Potential mainly probability refinement.
* **Test and decision.** Simulate alternating possessions with clock depletion, field position, turnover, scoring, endgame choice and era-specific overtime. Constrain location to the market. Compare to a normal-margin baseline and a simulation with common pace. Use common random draws and rerun close decisions to bound Monte Carlo noise. Require lower held-forward log loss, positive net and stable sides across seeds. Stop if Monte Carlo uncertainty spans the apparent advantage or only predicted totals improve.

### R13 · Hierarchical replacement distributions

* **Mechanism and novelty.** Explicit uncertainty over lineups and replacement quality may outperform C's point burden or A's oracle. Avoid double counting market information.
* **Inputs and cost.** D4–D5, optional D10. Role history available, confirmed pregame replacement distribution must be collected. 10–20 days, 10–50 CPU-hours. Low volume even at high accuracy.
* **Test and decision.** Partially pool player, position, team and opponent effects using prior-only snap and efficiency history. Marginalize over plausible workloads, compare with R03 and identical point-estimate model. Require extra net and lower log loss over both and stable results after dropping the largest QB episode. Retire if role uncertainty changes no decisions or only realized replacement labels help.

### R14 · Tracking teacher, public-data prediction

* **Mechanism and novelty.** Train an assignment or pressure model on tracking samples, then predict a team-level exposure distribution using only publicly available lagged features. F, L and M did not test transfer from measured spatial roles.
* **Inputs and cost.** D5, D7, D11. Restricted historical samples, no assumed live tracking. 15–30 days and possible GPU or licensing costs. High uncertainty, low expected near-term value.
* **Test and decision.** Hold out entire teams and later seasons for the representation, forbid future player or play labels in the student, compare to a matched-history public-only control. Advance only with better held-out assignment predictions and incremental winner lift. Stop before spending if licensing, alignment or deployment coverage fails. Do not substitute played matchups for expected assignments.

### R15 · Exchange price confirmation

* **Mechanism and novelty.** Independent order flow may corroborate a disagreement earlier than several common books. H lacks exchange depth and liquidity.
* **Inputs and cost.** D3, D12. Timestamped quotes, depth and resolution rules, historical availability uncertain. 5–10 days, 2–5 CPU-hours, possible licensing. Ten changes at 55% give one win.
* **Test and decision.** Predeclare liquidity and width filters without outcomes. Compare an exchange midpoint innovation to R02, with synchronized quotes and a low-liquidity placebo. Require legal historical retention, ≥80% usable coverage and positive all-game net over R02 after controls. Stop if a stale last trade, tie settlement, or quote format explains the gain.

## Sequence and stopping points

1. **Foundation, first week of research.** Build an isolated event resolver and immutable ledger. Verify exact baseline parity and publish rows of availability statistics only. Preserve all failures. No scheduled jobs in the operational repository.
2. **Next two weeks of engineering.** Prototype R01 clocks and R02 normalization on synthetic fixtures. Add R03 announcement capture and manual adjudication. Open R04 observation collection when permitted. Freeze costs and test plans before any new labels.
3. **First complete future season.** Run only predeclared, sealed designs. Any component lacking training receipts remains development-only. Separate early pilot coverage review from outcome analysis.
4. **Subsequent seasons.** Confirm unchanged candidates on enough independent time blocks. If switches are too rare, explicitly report what magnitude is ruled out. Avoid accumulating years for an approach whose perfect-case effect cannot matter. Reprioritize only by issuing a dated registry revision.

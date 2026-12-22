# Reproduction and evidence boundaries

**Research snapshot** taken 21 December 2026 Central time. Base [3cec55fb8bac0c278ac9d00bf881c1fbe28082cc](https://github.com/JacZerin24/nfl-pick-em/commit/3cec55fb8bac0c278ac9d00bf881c1fbe28082cc), committed 22 December 00:25:04 UTC, tree 9a7b18df530c1e64064097f0f04e3b58a57bceaf. Later scoreboard updates are intentionally outside this cut. All paths in this folder are research-only. No production script, job, model, threshold, role, result, historical record or original track report was changed.

### Provenance

I inventoried the recursive tree, main's 41 scripts, 20 workflows, validation and runner documentation, research reports and fixture, archived graded rows, immutable pick files, bookmaker and consensus files and all nine frozen files. Verified 784 relevant main file byte streams against Git blob IDs. I reviewed the major decision, training, selection, grading and collection code paths and separately inspected the following draft files at their respective heads. This was a focused source review, not a line-by-line certification of all code. I did not execute operational workflows, run draft training, fetch paid data or validate every raw JSON payload. I used the GitHub connector to retrieve the inputs because direct cloning was unavailable in the workspace.

| Draft | Pinned head | Evidence |
|---|---|---|
| [I #14](https://github.com/JacZerin24/nfl-pick-em/tree/54b49488fd8a6ecb9e459202e126a0341306f9a2/research) | 54b49488fd8a6ecb9e459202e126a0341306f9a2 | Injury interactions and proposed expanded registry |
| [J #16](https://github.com/JacZerin24/nfl-pick-em/tree/0ee059e24212c7748b2cc666bd0a5b24f043ae15/research) | 0ee059e24212c7748b2cc666bd0a5b24f043ae15 | Kickoff slots |
| [K #15](https://github.com/JacZerin24/nfl-pick-em/tree/a989b4df6a20d2a2e90ef049df8c82e11d7379c9/research) | a989b4df6a20d2a2e90ef049df8c82e11d7379c9 | Expanded efficiency |
| [L #17](https://github.com/JacZerin24/nfl-pick-em/tree/ff4b8898fe71de4a45235cc8c5a37d8777c50d98/research) | ff4b8898fe71de4a45235cc8c5a37d8777c50d98 | FTN charting |
| [M #18](https://github.com/JacZerin24/nfl-pick-em/tree/9a79532c171273f92fb42bc2872e7c4a24432cd9/research) | 9a79532c171273f92fb42bc2872e7c4a24432cd9 | Participation and coverage |

[Timing metadata](timing.json) contains the commit SHA and committer UTC returned by GitHub for each of 94 pick paths using the commits endpoint at the pinned base filtered by exact path. Recheck in a full checkout using `git log 3cec55fb --format='%H %cI' -- <path>`. Repository commit timestamps are corroborating evidence, not external delivery receipts. [Injury metadata](injury_assets.json) records the changing release listing, not the contents of those files.

### Rerun

From this research branch's repository root, use a disposable directory for the pinned base and inputs. Commands below assume Git, curl, tar and Python 3.12.16. The outputs were checked using pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. These are audit dependencies, separate from the production environment. No production imports are required except the isolated Track E functions.

```bash
set -eu
D=$(mktemp -d)
P="$PWD/research/project-75"
BASE=3cec55fb8bac0c278ac9d00bf881c1fbe28082cc
mkdir "$D/base"
git archive "$BASE" | tar -x -C "$D/base"
python3 -m venv "$D/venv"
PY="$D/venv/bin/python"
"$PY" -m pip install pandas==2.2.3 numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0
cd "$D"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
host=https://raw.githubusercontent.com
curl -fsSL "$host/nflverse/nfldata/f51ea68e191c1b0d09d43665f198fa6395b5f6ea/data/games.csv" -o games.csv
curl -fsSL "$host/fivethirtyeight/nfl-elo-game/fbec1afa38ece5befe24fb21be8ddba8eb160fe6/data/nfl_games.csv" -o elo.csv
nfelo="$host/greerreNFL/nfelo/c5b3d1054c31931d94340f8ec653f24b3c96c1a5/output_data"
curl -fsSL "$nfelo/nfelo_games.csv" -o nfelo.csv
curl -fsSL "$nfelo/historic_projected_spreads.csv" -o projections.csv
"$PY" "$P/audit.py" base games.csv > results.txt
"$PY" "$P/books.py" base > books.txt
"$PY" "$P/travel.py" base games.csv > travel.txt
"$PY" "$P/external.py" . > external.txt
for file in results.txt books.txt travel.txt external.txt
do
  diff -u "$P/$file" "$file"
done
```

Use a full clone containing the base commit. Preserve exact bytes, including final newlines. Do not run Python with assertions disabled. Floating-point optimization and printed table spacing can vary across platforms. Investigate differences in counts, signs, hashes or game IDs before relying on results. The retrieval recipe is for a machine with public GitHub access. The four Python analyses ran here against the connector-fetched files.

| Script and saved output | Test |
|---|---|
| [audit.py](audit.py) · [results](results.txt) | Pinned schedule, 2009–25 history, yearly summaries, Wilson intervals, game-specific Bernoulli convolutions, season resampling, sensitivity, power, current ledger and clock-only H matching. The field need is ceiling(.75N) minus correct and can be negative. |
| [books.py](books.py) · [books](books.txt) | Recompute 302 snapshots from paired prices and quantify clock and duplication risks, without outcomes. |
| [travel.py](travel.py) · [travel](travel.txt) | Invoke original E functions with only the schedule fields they consume. Substitute the original table import with an unused stub to avoid downloading PBP. Reproduce the base and expanded grids, no new tuning. |
| [external.py](external.py) · [external](external.txt) | Match basic Elo by date and team pair, normalize team aliases and score direction, join nfelo by game ID, discard all repeated IDs in the separate projection sensitivity. No 2026 external model grading. |

The scripts validate Git blob IDs for external CSVs. They contain no live inference or deployment entry point. First-party evidence for A–M is linked in [the audit](01-audit.md). Numerical claims in [the evidence review](03-evidence.md) are either labeled external reports or generated by these scripts. External forecast tables were treated as retrospective snapshots. Keep third-party raw files outside this research branch.

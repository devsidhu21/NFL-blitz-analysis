# NFL blitz analysis

A game-theory study of when NFL defenses blitz and whether it pays, by down and distance, offensive personnel, formation and quarterback type.

On every dropback a defensive coordinator chooses between a blitz (five or more pass rushers) and a standard rush (four or fewer, with seven or more in coverage), without knowing the offense's call. If both sides play optimally, game theory predicts the defense mixes its calls so that blitzing and not blitzing give up the same expected points in each situation. This repository tests that prediction on 96,610 NFL dropbacks from 2022 through November 26, 2026, with 123,478 from 2016–2021 as support, and contains every script behind the paper's numbers, plus an independent fact-checker that recomputes them from the raw data.

Author: Devin Sidhu. Status: working paper draft, December 2026.

## Main findings

Figures cover the regular season and playoffs. The first five findings and Section 7's matrix use 2022 through November 26, 2026; the others pool 2016 onward unless noted, and may be somewhat too favorable to the blitz for the reason in the fifth finding. "Blitz edge" means EPA allowed without a blitz minus EPA allowed with one, so a positive edge favors blitzing.

- **The blitz rate is a small lever.** At the headline edge, 10 more points of blitz rate are worth about 0.08 points a game. A defense's blitz rate carries over from season to season (correlation 0.56), but its gain from blitzing does not (−0.13), and neither does a quarterback's drop against the blitz (−0.24). Exploratory; paper Section 8.
- **Drive results do not back up the edge.** Drives with a blitz ended in touchdowns 0.9 points more often (p = 0.017), so the call sheet treats first down as a mix.
- **Judged by expected points, defenses blitz a little less than equilibrium play would suggest, but the evidence is modest.** On the 96,610 dropbacks of 2022–2026, all charted by FTN, defenses blitzed 25.6% of the time, and with controls for offense, defense, field position, score and quarter, blitzes gave up 0.021 fewer expected points per dropback (95% CI 0.001 to 0.041). Propensity weighting on 2022–2025 gives +0.018 (p = 0.118).
- **No single situation is established.** On 2022–2026 no down-and-distance group is significant on its own. On third and 10 or more, blitzes raise the sack rate by 4.5 points without lowering conversions.
- **The 2016–2021 counts are support, not the headline.** Adding them raises the edge to +0.031, but on the 2022 plays both providers charted, the older counts overstate what a blitz does (sack effect +6.4 vs +1.6 points), because they partly record the play's result.
- **The offensive look matters.** Among the common offensive looks, blitzing paid most against an under-center quarterback (+0.047 EPA per play) and against play action (+0.043), and least against screens (−0.059, which shrinks to −0.045 and loses significance after controls).
- **Who rushes matters at least as much as how many.** In 2022–2025, simulated pressures (four-man rushes that include a linebacker or defensive back) allowed −0.021 EPA per dropback, against +0.031 for standard four-man rushes and +0.029 for five-man blitzes, and matched the five-man blitz's pressure rate. With controls for offense, defense and situation, simulated pressures gave up 0.055 fewer EPA per dropback than standard four-man rushes (p = 0.013), against 0.018 fewer for five-man blitzes; the simulated-pressure vs five-man gap is not significant (p = 0.128). FTN records who rushed, not the pre-snap disguise.
- **Blitzes widen the range of outcomes.** In 2016–2025, pressure rises from 28.8% to 40.1% of dropbacks and sacks from 5.6% to 8.1%, but plays of 20+ yards also rise, from 7.8% to 9.4%. The older counts overstate the sack gap: on FTN's 2022–2025 calls alone, sacks rise from 6.1% to 7.9%.
- **Quarterbacks.** In the same situation, defenses blitz mobile quarterbacks who extend plays 4.1 percentage points more often than quick-release pocket passers. The blitz edge survives controls for the specific quarterback-season and for the same offense in the same game (+0.021 to +0.022 on 2022–2026).
- **One blitz definition across all eleven seasons.** Rusher counts come from NFL Next Gen Stats for 2016–2021 and FTN Data for 2022–2026, and the two disagree on 13% of the 2022 plays both charted. Translating Next Gen Stats counts onto FTN's definition gives an edge of +0.031 (95% CI +0.014 to +0.048). On that definition, blitz rates were about 21% from 2016 through 2022, then rose to 31.1% in 2026. The edge in 2022–2026 is smaller than in 2016–2021 (+0.021 vs +0.051), but the change is not statistically significant. Counting four-man rushes with a linebacker or DB as blitzes, as PFF does, leaves the edge positive (+0.027 in 2022–2025).
- **Run plays.** Public charting records blitzes only on dropbacks. The paper defines a run-play blitz as the same pre-snap call (five or more sent) and sets out two rules. Rule 1, a Big Data Bowl 2020 handoff flag, marks 19.7% of 2017–2019 runs; it moves with the defense's pass-blitz calls from game to game, but it also partly records the play's result, so run estimates are upper bounds. Rule 2, a pre-reaction tracking model, is written but has no data, because the 2024 and 2025 Big Data Bowl releases were withdrawn.
- **Offensive personnel, runs included.** On 2022–2025 passes, the blitz edge against heavy personnel (0–1 WR) is −0.056, against +0.023 for spread (difference p = 0.087). Heavy offenses run on two plays in three, and once an upper bound for runs is counted the gap is not established. The loss on passes is concentrated inside the 10-yard line (−0.372 in 2022–2025, p = 0.022; −0.555 in 2016–2021, p = 0.006), a pattern found by looking, not a pre-set test.
- **The offense's side.** In 2017–2019, passing beat running by 0.130 EPA per play at the defense's actual blitz rate, so by EPA alone offenses ran too often. Against defenses that had blitzed more in earlier games, offenses called more screens (the one design that does better against a blitz) and less play action (the common design blitzes hurt most). The blitz edge is about the same behind man and zone coverage (2023–2025).

## Repository layout

| Path | What it does |
|---|---|
| `download_data.py` | Downloads the public nflverse files into `data/` (about 260 MB). |
| `scripts/config.py` | Paths and settings. Every one can be overridden with an environment variable (below). |
| **Pipeline** | |
| `scripts/build_dataset.py` | Builds the dropback-level dataset `data/dropbacks_2016_2026.parquet`: play-by-play joined to rusher counts (NGS 2016–2021, FTN 2022–2026), personnel, formation, pressure and coverage. |
| `scripts/analyze_blitz.py` | League, situation, team and pre-snap-look tables. Fixed-effects regressions, team shrinkage, the 2022 NGS-vs-FTN bridge. |
| `scripts/section_tables.py` | Paper tables by formation, personnel, defensive package and rush type, plus the joint model. |
| `scripts/qb_archetypes.py` | Quarterback-season profiles (mobility, Next Gen Stats time to throw), archetypes (with a buffer against season-to-season flipping), continuous mobility and time-to-throw models, who gets blitzed, and the edge with quarterback controls. |
| `scripts/harmonize_definitions.py` | Translates Next Gen Stats counts onto FTN's definition. Produces the translation table, stability checks, eras, season trend, situations and the who-rushes check. |
| `scripts/offense_response.py` | The offense's side of the game: whether the run-play flag tracks blitz calls, run or pass against blitz or no blitz (2017–2019), pass designs (2022–2026), whether each side responds to the other's earlier-game tendencies, and man vs zone (2023–2025). Needs `out/bdb2020/run_outcomes_joined.csv` from the run-play scripts. |
| `scripts/personnel_runs.py` | Blitz edge by offensive personnel with run plays counted (paper Section 5.6): passes 2022–2025, runs 2017–2019, the two combined with a break-even, and passes inside the 10-yard line. Needs `out/bdb2020/run_outcomes_joined.csv` from the run-play scripts. |
| `scripts/equilibrium_tests.py` | Propensity weighting (paper 4.7) and the further equilibrium tests of Section 6: third down with conversions, sacks and big plays beside EPA; serial correlation and predictability of blitz calls; an out-of-sample check (cells picked on 2016-2023, checked on 2024-2026); win probability late in close games. |
| `scripts/lead_sample.py` | The headline sample, 2022–2026 on FTN's own counts: the 2022 check of the translated counts against FTN's call, plus situations, third down, win probability, propensity weighting, the look model and the quarterback models. |
| `scripts/team_value.py` | What a team can use (Section 8): the value of a higher blitz rate, whether blitz splits repeat, simulated pressure against the five-man blitz, how drives end after a blitz, and which opponents to blitz. Run it before `decision_matrix.py`, which uses its drive check. |
| `scripts/decision_matrix.py` | The Section 7 decision matrix on 2022–2026: blitz edge by situation and quarterback archetype, for every formation and score filter, with empirical-Bayes shrinkage, a blitz / mix / don't-blitz lean and a false-discovery-rate check. Writes the data for the interactive call sheet. |
| `scripts/tendency_design.py` | An instrument based on blitz tendency, kept for the record. It fails its own validation and is not used in the paper. |
| **Checks** | |
| `scripts/verify_independent.py` | Recomputes the research-notes tables from the raw files with separate code (217 checks). |
| `scripts/factcheck_paper.py` | Recomputes every number printed in the paper from the raw data, with its own fixed-effects and clustered-standard-error routines (1,507 checks). The run-play numbers also need the Big Data Bowl 2020 `train.csv` (set `BDB2020_TRAIN`). |
| `scripts/film_sample_2022.py` | Draws the blind film check of 2022 pass plays: 12 random games, every dropback where Next Gen Stats and FTN disagree on blitz or no blitz, plus plays where they agree as controls. `--score` compares a filled-in workbook with both providers. |
| `scripts/fresh_games_test.py` | The one-time test on 2026 games after November 26, with criteria fixed in advance in `docs/fresh_games_test.md`. Refuses to run before Week 18 is over and charted; `--rehearse` runs the same code on Weeks 12-18 of 2025. |
| `scripts/make_notebook.py` | Packages the fact-checker as a self-contained notebook. |
| **Reports** | |
| `scripts/make_paper_html.py` | Writes the paper draft and the registry of every number in it (`out/paper_claims.csv`). |
| `scripts/make_doc_html.py`, `make_factcheck_html.py`, `make_limitations_html.py` | The research notes, the fact-check log and the limitations document. |
| `scripts/export_workbook.py` | All tables in one Excel workbook. |
| **Run plays** (`run_blitz/`) | |
| `bdb2020_snapshot_blitz.py` | Big Data Bowl 2020 (one frame at the handoff, 2017–2019 runs). Flags off-ball linebackers and DBs already in the backfield. |
| `bdb2020_run_blitz_outcomes.py` | Joins those flags to play-by-play outcomes. Read the results as an upper bound, because the flag partly records the result. |
| `bdb2025_run_blitz.py` | Run-blitz detector for Big Data Bowl 2025 full tracking. It trains on pass plays, using PFF's `wasInitialPassRusher` labels, from alignment, pre-snap movement and the first 0.1 s after the snap, then applies the model to runs. |
| `film_sample.py` | Draws the blind film-charting sample for checking the run-play flag against All-22 film: every 1st- and 2nd-down run in 12 random 2017–2019 games, with the flag held back in a separate key file. |
| `make_fake_bdb.py` | Synthetic Big Data Bowl 2025 files with planted blitzes, for testing the detector without the real data. |
| `notebooks/` | The paper fact-check notebook (runs on Colab: Runtime, Run all) and the Big Data Bowl 2025 detector notebook. |

## Reproducing the results

Tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt
python download_data.py                     # nflverse files into data/

python scripts/build_dataset.py             # data/dropbacks_2016_2026.parquet
python scripts/analyze_blitz.py             # out/*.csv
python scripts/section_tables.py            # out/paper/*.csv
python scripts/qb_archetypes.py             # out/qb/*.csv
python scripts/harmonize_definitions.py     # out/definitions/*.csv
python scripts/verify_independent.py        # prints FAILED CHECKS: none

# run plays (needs the Big Data Bowl 2020 train.csv in data/bdb2020/)
python run_blitz/bdb2020_snapshot_blitz.py
python run_blitz/bdb2020_run_blitz_outcomes.py   # out/bdb2020/run_outcomes_joined.csv
python scripts/offense_response.py          # out/offense/*.csv
python scripts/personnel_runs.py            # out/personnel/*.csv (Section 5.6, personnel with runs counted)
python scripts/equilibrium_tests.py         # out/eq/*.csv (propensity weighting, Section 6 tests)
python scripts/lead_sample.py               # out/lead/*.csv (2022-2026 headline sample)
python scripts/team_value.py                # out/team/*.csv (Section 8, what a team can use)
python scripts/decision_matrix.py           # out/decision/*.csv, matrix.json (Section 7 decision matrix)

python scripts/make_paper_html.py           # out/paper_draft.html, out/paper_claims.csv
(cd out && BDB2020_TRAIN=../data/bdb2020/train.csv python ../scripts/factcheck_paper.py paper_claims.csv paper_claims_qb_examples.csv)
python scripts/export_workbook.py           # out/nfl_blitz_data_tables_v4.xlsx
python scripts/make_factcheck_html.py SHEET_URL NOTEBOOK_URL   # out/factcheck_log.html; reads the counts from out/factcheck_report.csv, so run it after factcheck_paper.py
```

Run `factcheck_paper.py` with `NFL_DATA` pointing at the data folder (for example `NFL_DATA=../data`), or it downloads its own copy. It writes `factcheck_report.csv` and prints how many of the paper's numbers match.

**Settings** (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `NFL_DATA` | `data/` | nflverse files and the built dataset |
| `NFL_OUT` | `out/` | All generated tables and documents |
| `NFL_LAST_GAME_DATE` | `2026-11-26` | Last 2026 game included. The published numbers use games through this date. Set it to an empty string to use every game in the files. |
| `BDB2020_DIR` | `data/bdb2020/` | Folder holding the Big Data Bowl 2020 `train.csv` |
| `BDB2020_TRAIN` | `train.csv` | Path to that file, for `factcheck_paper.py` |
| `BDB_DIR` | | Folder holding the Big Data Bowl 2025 files, for `bdb2025_run_blitz.py` |

nflverse rebuilds play-by-play when its EPA model changes. After such a rebuild, counts and blitz rates should not change, but EPA-based numbers can move slightly.

## Definitions

- **Blitz:** five or more pass rushers. This matches FTN's published team blitz rates (within 0.4 points for every team FTN listed for 2024).
- **Sample:** every quarterback dropback, including sacks, scrambles and accepted-penalty plays, with valid EPA and a pass-rusher count.
- **Rush types (2022–2025):** drop eight (three or fewer rushers), simulated pressure (four rushers including a linebacker or DB), standard four, five-man, and six or more.
- **Controls:** the cell is situation × field position × score × quarter, plus yards to go. Fixed effects are offense-season and defense-season, or same offense in the same game. Standard errors are clustered by game.
- **One definition:** each Next Gen Stats rusher count is replaced by the share of 2022 plays with that count that FTN called a blitz (five rushers: 60%; four: 3.5%), and that probability enters the regressions in place of the 0/1 blitz indicator.

## Fact-checking

Every number the paper prints is registered with its unrounded value in `out/paper_claims.csv`. `scripts/factcheck_paper.py` rebuilds the data from the raw nflverse files with separately written code and recomputes each number. The last run (December 25, 2026) matched all 1,507 numbers and labels (1,455 numbers, 52 quarterback labels) at printed precision. `scripts/verify_independent.py` does the same for the research-notes tables (217 of 217). The fact-check code is independent of the analysis code but not of its author's reading of the data. An outside rebuild of the two headline numbers (25.6% blitz rate, +0.021 edge, 2022–2026) would be the strongest check.

## Main limitations

- Blitzes are charted only on dropbacks, so the early-down conclusions apply to passes. The run-play flag partly records the play's result, so run-play estimates are upper bounds until it is checked against film or full tracking.
- Blitz calls are not random. The controls rule out team, quarterback and same-game explanations, but not play-by-play reads.
- The translation to one definition assumes the 2022 mapping between Next Gen Stats and FTN held for 2016–2021. It cannot be checked before 2022, and within 2022 the translated counts overstate the blitz's effect, so results that use 2016–2021 are support only.
- The headline interval only just excludes zero, and situation-level estimates on 2022–2026 are imprecise.
- Many situation-by-look splits are reported, so some significant results are expected by chance.

## Data sources and attribution

Data files are not included in this repository. `download_data.py` fetches them from the [nflverse data releases](https://github.com/nflverse/nflverse-data/releases).

- **Play-by-play:** nflfastR via nflverse.
- **FTN charting** (pass rushers, blitzers, box count, play action, screens, 2022–2026): FTN Data via nflverse, under CC-BY-SA 4.0. Credit "FTN Data via nflverse". See the [FTN charting data dictionary](https://nflreadr.nflverse.com/articles/dictionary_ftn_charting.html).
- **Participation** (personnel, formation, pressure, coverage, Next Gen Stats rusher counts): credit "NFL NextGenStats via nflverse" for 2016–2022 and "FTN Data via nflverse" for 2023 onward. See [load_participation](https://nflreadr.nflverse.com/reference/load_participation.html).
- **Next Gen Stats passing** (time to throw): NFL Next Gen Stats via nflverse. See the [data dictionary](https://nflreadr.nflverse.com/articles/dictionary_nextgen_stats.html).
- **Big Data Bowl 2020 and 2025:** Kaggle competition data, used under each competition's rules. It is not redistributed here. The 2024 and 2025 files have been removed from Kaggle at the host's request.

# Test on fresh games: criteria fixed in advance

Approved by Devin Sidhu on December 24, 2026 (Pacific time), before any blitz result from the test games had been looked at. `scripts/fresh_games_test.py` carries out exactly what is written here. If either file has to change before the run, the change and its reason go in the log at the bottom.

## Games

2026 regular-season games played after November 26, 2026, through the end of Week 18 (January 10, 2027). That is about 105 games and 7,700 dropbacks. Playoff games are left out. The test runs once, after FTN has charted these games.

## Definitions

- **Blitz:** five or more pass rushers by FTN's count.
- **Plays:** the paper's filters (quarterback dropbacks with a down, valid EPA and a rusher count; no spikes or kneels).
- **Errors:** clustered by game.

## The three tests

| Test | Result on 2022 to November 26, 2026 | Model | Confirmed if | Chance of confirming if that result is right |
|---|---|---|---|---|
| 1. Blitzes give up fewer expected points | +0.021 per dropback | EPA on blitz; offense-season, defense-season and situation-cell fixed effects; yards to go | edge above zero | 14% |
| 2. Blitzes raise the sack rate | +1.8 points | same, with sacks as the outcome | increase above zero | 84% |
| 3. Blitz calls streak | +5.6 points | blitz on the defense's previous dropback of the game; defense-season and situation-cell fixed effects; yards to go, as in paper Section 6.2 | increase above zero | over 95% |

Each test is one-sided. The three together are held to 5% with the Holm correction. The chances in the table are before that correction, which lowers them somewhat.

## Verdicts

- **Test 1** has three possible verdicts. *Confirmed*: it passes the Holm-corrected test, which takes an edge of about +0.06 or more. *Contradicted*: the 95% interval lies wholly below +0.021, which takes an edge of about -0.05 or worse. *Inconclusive*: anything else. Inconclusive is the most likely verdict, because these games are too few to detect an edge of 0.021.
- **Tests 2 and 3** are *confirmed* or *not confirmed*.
- All three results are published whatever they are, beside a new 2022-2026 estimate that includes these games.
- Anything else computed from these games, including any single down and distance, is exploratory and is labeled so.

## Log

- December 24, 2026: criteria fixed. Yards to go is written out for test 3; it was already in the Section 6.2 model that gave +5.6 points.

"""The one-time test on games after November 26, 2026. Criteria: docs/fresh_games_test.md, fixed before the games were looked at.

    python scripts/fresh_games_test.py             # the test itself; refuses to run before Week 18 is over and charted
    python scripts/fresh_games_test.py --rehearse  # same code on Weeks 12-18 of 2025, games the paper already uses

The test needs fresh downloads of play_by_play_2026.parquet and ftn_charting_2026.parquet: download_data.py skips files that
already exist, so delete those two first. Writes out/fresh_games/results.csv and refuses to overwrite a finished test.
"""
from config import DATA, OUT as _OUT, LAST_GAME_DATE_2026  # noqa: E402
import datetime as dt
import os
import sys
import numpy as np
import pandas as pd
import pyfixest as pf

REHEARSE = "--rehearse" in sys.argv
PAPER_EDGE = 0.021
PAPER_CUTOFF = "2026-11-26"
LAST_WEEK = 18
GAMES_2026 = 272
RUN_FROM = dt.date(2027, 1, 11)
MIN_CHARTED = 0.95
FE = "ds + os + cell"
OUT = f"{_OUT}/fresh_games"


def situation(a, t):
    if a == 1:
        return "1st down"
    if a == 2:
        return "2nd & 1-6" if t <= 6 else "2nd & 7+"
    if a == 3:
        return "3rd & 1-4" if t <= 4 else ("3rd & 5-9" if t <= 9 else "3rd & 10+")
    return "4th down"


def load(season, keep, playoffs=False):
    """Dropbacks of one season with FTN rusher counts, using build_dataset.py's filters. keep(pbp) picks the games."""
    cols = ["game_id", "play_id", "season", "season_type", "week", "game_date", "posteam", "defteam", "down", "ydstogo", "yardline_100", "qtr",
            "score_differential", "play_type", "qb_dropback", "sack", "epa"]
    p = pd.read_parquet(f"{DATA}/play_by_play_{season}.parquet", columns=cols)
    p = p[((p.season_type == "REG") | playoffs) & keep(p)]
    f = pd.read_parquet(f"{DATA}/ftn_charting_{season}.parquet", columns=["nflverse_game_id", "nflverse_play_id", "n_pass_rushers"])
    f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    p = p[(p.qb_dropback == 1) & p.epa.notna() & p.down.notna() & ~p.play_type.isin(["qb_spike", "qb_kneel"])]
    p = p.merge(f, on=["game_id", "play_id"], how="left")
    return p


def prepare(d):
    d = d[d.n_pass_rushers > 0].sort_values(["game_id", "defteam", "play_id"]).reset_index(drop=True)
    d["blitz"] = (d.n_pass_rushers >= 5).astype(float)
    d["prev_blitz"] = d.groupby(["game_id", "defteam"]).blitz.shift()
    d["ds"], d["os"] = d.defteam + d.season.astype(str), d.posteam + d.season.astype(str)
    yl = pd.cut(d.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str)
    sd = pd.cut(d.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str)
    sit = pd.Series([situation(a, t) for a, t in zip(d.down, d.ydstogo)], index=d.index)
    d["cell"] = sit + "|" + yl + "|" + sd + "|" + d.qtr.astype(int).astype(str)
    return d


def estimate(d, y, x, fe, sign):
    """Slope of y on x, signed so that a positive number is the direction the paper found, with a one-sided p-value."""
    t = pf.feols(f"{y} ~ {x} + ydstogo | {fe}", data=d, vcov={"CRV1": "game_id"}).tidy().loc[x]
    est, two = sign * t.Estimate, t["Pr(>|t|)"]
    lo, hi = sorted((sign * t["2.5%"], sign * t["97.5%"]))
    return {"estimate": est, "se": t["Std. Error"], "ci_low": lo, "ci_high": hi, "p_one_sided": two / 2 if est > 0 else 1 - two / 2}


def three_tests(d):
    r = pd.DataFrame([{"test": "1. expected points", **estimate(d, "epa", "blitz", FE, -1)},
                      {"test": "2. sack rate", **estimate(d, "sack", "blitz", FE, 1)},
                      {"test": "3. calls streak", **estimate(d[d.prev_blitz.notna()], "blitz", "prev_blitz", "ds + cell", 1)}])
    order = r.p_one_sided.to_numpy().argsort()
    holm = np.minimum(1, np.maximum.accumulate(r.p_one_sided.to_numpy()[order] * np.arange(len(r), 0, -1)))
    r.loc[order, "p_holm"] = holm
    r["verdict"] = np.where(r.p_holm < 0.05, "confirmed", "not confirmed")
    if r.verdict[0] != "confirmed":
        r.loc[0, "verdict"] = "contradicted" if r.ci_high[0] < PAPER_EDGE else "inconclusive"
    return r


def main():
    path = f"{OUT}/{'rehearsal' if REHEARSE else 'results'}.csv"
    if REHEARSE:
        d = load(2025, lambda p: p.week >= 12)
    else:
        # these checks count games and charted plays only; no outcome is computed until all of them pass
        if dt.date.today() < RUN_FROM:
            sys.exit(f"Not yet: the test runs once, from {RUN_FROM}, after Week {LAST_WEEK}.")
        if os.path.exists(path):
            sys.exit(f"The test has already been run: see {path}.")
        g = pd.read_parquet(f"{DATA}/play_by_play_2026.parquet", columns=["game_id", "season_type"])
        n = g[g.season_type == "REG"].game_id.nunique()
        if n < GAMES_2026 - 1:                      # one fewer allows for a cancelled game
            sys.exit(f"Only {n} of {GAMES_2026} regular-season games are in play_by_play_2026.parquet; download it again.")
        if LAST_GAME_DATE_2026 != PAPER_CUTOFF:
            sys.exit(f"NFL_LAST_GAME_DATE must stay at {PAPER_CUTOFF}: it marks where the paper's sample ends.")
        d = load(2026, lambda p: p.game_date > PAPER_CUTOFF)
        by_game = (d.n_pass_rushers > 0).groupby(d.game_id).mean()
        if by_game.min() < 0.5 or (d.n_pass_rushers > 0).mean() < MIN_CHARTED:
            sys.exit(f"FTN charting is incomplete ({(d.n_pass_rushers > 0).mean():.1%} of dropbacks, {(by_game < 0.5).sum()} games mostly missing); try again later.")
    d = prepare(d)
    r = three_tests(d).assign(games=d.game_id.nunique(), dropbacks=len(d), blitz_rate=d.blitz.mean())
    if not REHEARSE:                                # the updated 2022-2026 estimate published beside the test: the paper's sample plus these games
        a = pd.concat([load(y, lambda p: p.week > 0, playoffs=y < 2026) for y in range(2022, 2027)], ignore_index=True)
        a = three_tests(prepare(a))
        r["all_2022_2026"], r["all_2022_2026_se"] = a.estimate, a.se
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(path, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Build the dropback-level analysis dataset for the NFL blitz study.

Sources (all from the nflverse project, https://github.com/nflverse/nflverse-data):
  - play_by_play_{season}.parquet   : nflfastR play-by-play with EPA, success, WPA
  - ftn_charting_{season}.parquet   : FTN Data charting (pass rushers, blitzers, box count,
                                      QB alignment, play action, screens, motion)
  - pbp_participation_{season}.parquet : NGS/FTN participation (offensive & defensive personnel,
                                      formation, coverage, man/zone, pressure, time to throw)

Universe: every QB dropback (qb_dropback == 1, incl. sacks, scrambles and accepted-penalty
plays) with valid EPA and FTN pass-rusher charting, regular season + playoffs.

Blitz definition (primary): 5+ pass rushers (FTN n_pass_rushers).  Secondary fields keep
FTN's n_blitzers (non-traditional rushers: LB/DB) so 'simulated pressure' (<=4 rushers incl.
a blitzer) can be separated from a standard 4-man rush.
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import re
import sys
import numpy as np
import pandas as pd

DATA = _DATA
SEASONS = list(range(2016, 2027))

PBP_COLS = [
    "game_id", "play_id", "season", "season_type", "week", "posteam", "defteam",
    "down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "score_differential",
    "play_type", "qb_dropback", "qb_scramble", "sack", "pass_attempt", "complete_pass",
    "interception", "fumble_lost", "touchdown", "pass_touchdown", "first_down", "first_down_pass",
    "first_down_penalty", "yards_gained", "air_yards", "penalty", "epa", "success", "wpa",
    "wp", "desc", "passer_player_name",
]


def personnel_from_positions(pos):
    """2023+ participation lists every position, e.g. 'C;QB;RB;T;T;T;T;TE;WR;WR;WR'."""
    if not isinstance(pos, str) or not pos:
        return np.nan
    p = pos.split(";")
    rb = p.count("RB") + p.count("FB")
    te = p.count("TE")
    wr = p.count("WR")
    if rb + te + wr == 0:
        return np.nan
    return f"{rb}{te}"


def personnel_from_ngs(s):
    """2022 participation uses NGS strings, e.g. '1 RB, 1 TE, 3 WR' (RB includes FB)."""
    if not isinstance(s, str) or not s:
        return np.nan
    d = {k: int(v) for v, k in re.findall(r"(\d+) (RB|TE|WR|OL|DL|LB|DB|QB)", s)}
    if not d:
        return np.nan
    return f"{d.get('RB', 0)}{d.get('TE', 0)}"


def wr_from_positions(pos):
    """Wide receivers listed on the field (2023+). Counted, not inferred as 5 - RB - TE, which miscounts plays with a sixth lineman."""
    if personnel_from_positions(pos) is np.nan:
        return np.nan
    return pos.split(";").count("WR")


def wr_from_ngs(s):
    """Wide receivers listed on the field (through 2022)."""
    if personnel_from_ngs(s) is np.nan:
        return np.nan
    m = re.search(r"(\d+) WR", s)
    return int(m.group(1)) if m else 0


def dbs_from_positions(pos):
    if not isinstance(pos, str) or not pos:
        return np.nan
    p = pos.split(";")
    return sum(p.count(x) for x in ("CB", "S", "FS", "SS", "DB"))


def dbs_from_ngs(s):
    if not isinstance(s, str) or not s:
        return np.nan
    m = re.search(r"(\d+) DB", s)
    return int(m.group(1)) if m else np.nan


def dd_bucket(down, togo):
    if down == 1:
        return "1st & 10" if togo == 10 else ("1st & 11+" if togo > 10 else "1st & <10")
    if down == 2:
        if togo <= 3: return "2nd & 1-3"
        if togo <= 6: return "2nd & 4-6"
        if togo <= 10: return "2nd & 7-10"
        return "2nd & 11+"
    if down == 3:
        if togo <= 2: return "3rd & 1-2"
        if togo <= 4: return "3rd & 3-4"
        if togo <= 6: return "3rd & 5-6"
        if togo <= 9: return "3rd & 7-9"
        if togo <= 14: return "3rd & 10-14"
        return "3rd & 15+"
    if down == 4:
        return "4th & 1-2" if togo <= 2 else "4th & 3+"
    return np.nan


BUCKET_ORDER = ["1st & 10", "1st & <10", "1st & 11+", "2nd & 1-3", "2nd & 4-6", "2nd & 7-10",
                "2nd & 11+", "3rd & 1-2", "3rd & 3-4", "3rd & 5-6", "3rd & 7-9", "3rd & 10-14",
                "3rd & 15+", "4th & 1-2", "4th & 3+"]


NGS_FORM = {"SHOTGUN": "S", "PISTOL": "P", "EMPTY": "S", "WILDCAT": "S",
            "SINGLEBACK": "U", "I_FORM": "U", "JUMBO": "U"}


def load_season(y):
    pbp = pd.read_parquet(f"{DATA}/play_by_play_{y}.parquet", columns=PBP_COLS + ["game_date"])
    if y == 2026 and LAST_GAME_DATE_2026:          # pin the in-progress season to the games the published results use
        pbp = pbp[pbp.game_date <= LAST_GAME_DATE_2026]
    pbp = pbp.drop(columns="game_date")
    df = pbp
    if y >= 2022:
        ftn = pd.read_parquet(f"{DATA}/ftn_charting_{y}.parquet")
        ftn = ftn.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        ftn = ftn.drop(columns=["season", "week", "date_pulled", "ftn_game_id", "ftn_play_id"])
        df = df.merge(ftn, on=["game_id", "play_id"], how="left")
    else:
        for c in ["qb_location", "n_offense_backfield", "n_defense_box", "is_no_huddle", "is_motion", "is_play_action",
                  "is_screen_pass", "is_rpo", "n_blitzers", "n_pass_rushers"]:
            df[c] = np.nan
    try:
        part = pd.read_parquet(f"{DATA}/pbp_participation_{y}.parquet")
        part = part.rename(columns={"nflverse_game_id": "game_id"})
        if "offense_positions" in part.columns:
            part["off_pers"] = part["offense_positions"].map(personnel_from_positions)
            part["off_wr"] = part["offense_positions"].map(wr_from_positions)
            part["def_dbs"] = part["defense_positions"].map(dbs_from_positions)
        else:
            part["off_pers"] = part["offense_personnel"].map(personnel_from_ngs)
            part["off_wr"] = part["offense_personnel"].map(wr_from_ngs)
            part["def_dbs"] = part["defense_personnel"].map(dbs_from_ngs)
        part["ngs_rushers"] = part["number_of_pass_rushers"] if y <= 2022 else np.nan
        keep = ["game_id", "play_id", "off_pers", "off_wr", "def_dbs", "offense_formation", "defenders_in_box",
                "was_pressure", "time_to_throw", "defense_man_zone_type", "defense_coverage_type", "ngs_rushers"]
        part = part[keep].drop_duplicates(["game_id", "play_id"])
        df = df.merge(part, on=["game_id", "play_id"], how="left")
    except FileNotFoundError:
        for c in ["off_pers", "off_wr", "def_dbs", "offense_formation", "defenders_in_box", "was_pressure",
                  "time_to_throw", "defense_man_zone_type", "defense_coverage_type", "ngs_rushers"]:
            df[c] = np.nan
    # one rusher count per play: NGS before 2022, FTN from 2022
    if y <= 2021:
        df["n_pass_rushers"] = df["ngs_rushers"]
        df["rusher_source"] = "NGS"
        # formation and box from NGS participation
        df["qb_location"] = df["offense_formation"].map(NGS_FORM)
        df["n_offense_backfield"] = np.where(df["offense_formation"] == "EMPTY", 0,
                                             np.where(df["offense_formation"].notna(), 1, np.nan))
        df["n_defense_box"] = df["defenders_in_box"]
    else:
        df["rusher_source"] = "FTN"
    return df


def main():
    frames = []
    for y in SEASONS:
        d = load_season(y)
        n_all = len(d)
        d = d[(d["qb_dropback"] == 1) & d["epa"].notna() & d["down"].notna()]
        d = d[~d["play_type"].isin(["qb_spike", "qb_kneel"])]
        n_db = len(d)
        d = d[d["n_pass_rushers"].notna() & (d["n_pass_rushers"] > 0)]
        print(f"{y}: pbp rows {n_all}, dropbacks {n_db}, with rusher charting {len(d)} "
              f"({len(d)/n_db:.1%}) source {d.rusher_source.iloc[0]}", file=sys.stderr)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    df["down"] = df["down"].astype(int)
    df["dd"] = [dd_bucket(a, b) for a, b in zip(df["down"], df["ydstogo"])]
    df["rushers"] = df["n_pass_rushers"].astype(int)
    df["blitz"] = (df["rushers"] >= 5).astype(int)
    df["rush_type"] = np.select(
        [df["rushers"] <= 3, (df["rushers"] == 4) & (df["n_blitzers"] > 0), df["rushers"] == 4,
         df["rushers"] == 5, df["rushers"] >= 6],
        ["3 or fewer (drop 8)", "4 w/ blitzer (sim pressure)", "4-man (standard)", "5-man blitz",
         "6+ man blitz"], default="other")
    df["ftn_blitz"] = np.where(df["n_blitzers"].notna(), (df["n_blitzers"] > 0).astype(float), np.nan)
    df["ngs_blitz_2022"] = np.where((df["season"] == 2022) & (df["ngs_rushers"] > 0), (df["ngs_rushers"] >= 5).astype(float), np.nan)
    nb = df["n_blitzers"].isna() & (df["rushers"] == 4)
    df.loc[nb, "rush_type"] = "4-man (blitzer not charted)"

    # outcome measures (defense allows)
    off_td = (df["touchdown"] == 1) & (df["fumble_lost"] != 1) & (df["interception"] != 1)
    df["conv"] = ((df["first_down"] == 1) | off_td).astype(int)
    df["explosive"] = ((df["yards_gained"] >= 20) & (df["sack"] != 1)).astype(int)
    df["turnover"] = ((df["interception"] == 1) | (df["fumble_lost"] == 1)).astype(int)

    # personnel grouping (offense), 2022-2025 only
    main_groups = {"11", "12", "21", "13", "10", "22", "20"}
    df["off_pers_grp"] = df["off_pers"].where(df["off_pers"].isin(main_groups),
                                             np.where(df["off_pers"].notna(), "other", None))
    df["def_pkg"] = pd.cut(df["def_dbs"], [-1, 3, 4, 5, 6, 11],
                           labels=["Heavy (3- DB)", "Base (4 DB)", "Nickel (5 DB)", "Dime (6 DB)",
                                   "Quarter+ (7+ DB)"]).astype(object)
    # formation from FTN (consistent all seasons): QB alignment + empty backfield
    qb = df["qb_location"].map({"S": "Shotgun", "U": "Under center", "P": "Pistol"})
    df["qb_align"] = qb
    df["empty"] = (df["n_offense_backfield"] == 0).astype(int)
    df["formation"] = np.where(df["empty"] == 1, "Empty (" + qb.fillna("?") + ")", qb)
    df["box"] = df["n_defense_box"]
    df["man_zone"] = df["defense_man_zone_type"].map({"MAN_COVERAGE": "Man", "ZONE_COVERAGE": "Zone"})
    df["coverage"] = df["defense_coverage_type"]
    df["pressure"] = df["was_pressure"].astype("float")
    # NGS participation (2016-2022) leaves pressure blank on sacks; in 2023-2025 FTN marks every sack as a pressure,
    # so a sack with no label is counted as a pressure.
    df.loc[(df["sack"] == 1) & df["pressure"].isna() & (df["season"] <= 2025), "pressure"] = 1.0
    df["red_zone"] = (df["yardline_100"] <= 20).astype(int)

    out = df[[
        "game_id", "play_id", "season", "season_type", "week", "rusher_source", "ngs_rushers", "ngs_blitz_2022", "posteam", "defteam", "down",
        "ydstogo", "dd", "yardline_100", "red_zone", "qtr", "game_seconds_remaining",
        "score_differential", "wp", "rushers", "n_blitzers", "blitz", "ftn_blitz", "rush_type",
        "epa", "success", "wpa", "conv", "explosive", "turnover", "sack", "interception",
        "complete_pass", "pass_attempt", "qb_scramble", "yards_gained", "air_yards", "pressure",
        "time_to_throw", "off_pers", "off_wr", "off_pers_grp", "def_dbs", "def_pkg", "qb_align", "empty",
        "formation", "box", "is_play_action", "is_screen_pass", "is_rpo", "is_motion",
        "is_no_huddle", "man_zone", "coverage", "passer_player_name", "desc",
    ]]
    out.to_parquet(f"{DATA}/dropbacks_2016_2026.parquet", index=False)
    print(out.shape, file=sys.stderr)


if __name__ == "__main__":
    main()

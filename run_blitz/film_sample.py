"""Blind film-charting sample for checking the run-play blitz flag (paper Rule 1, Section 1.6).

Picks 12 random regular-season games from the Big Data Bowl 2020 run set (4 per season, 2017-2019, fixed seed) and lists every
1st- and 2nd-down run in them, in game order, with what is needed to find each play on All-22 film. The flag is NOT included in the
charting sheet so the charting is blind; film_key.csv holds it for the comparison afterwards (regenerate it with this script).
Outputs: out/film_check/run_blitz_film_charting.xlsx, out/film_check/film_key.csv
"""
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "scripts"))
from config import DATA as _DATA, OUT as _OUT  # noqa: E402
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

OUT = f"{_OUT}/film_check"
_os.makedirs(OUT, exist_ok=True)
runs = pd.read_csv(f"{_OUT}/bdb2020/run_outcomes_joined.csv")
pbp = pd.concat([pd.read_parquet(f"{_DATA}/play_by_play_{y}.parquet",
                                 columns=["old_game_id", "play_id", "game_id", "game_date", "week", "season_type", "home_team", "away_team",
                                          "posteam", "defteam", "qtr", "time", "down", "ydstogo", "yrdln", "desc"]) for y in (2017, 2018, 2019)])
pbp["old_game_id"] = pbp.old_game_id.astype("int64")
r = runs.merge(pbp, left_on=["GameId", "play_id"], right_on=["old_game_id", "play_id"], suffixes=("", "_pbp"))
r = r[(r.season_type == "REG") & r.down.isin([1, 2])]
rng = np.random.default_rng(20261202)
games = []
for s in (2017, 2018, 2019):
    g = sorted(r[r.season == s].game_id.unique())
    games += list(rng.choice(g, 4, replace=False))
x = r[r.game_id.isin(games)].copy()
for c in ["home_team", "away_team", "posteam", "defteam"]:
    x[c] = x[c].replace({"LV": "OAK"})   # the Raiders played in Oakland through 2019
x["clock_sec"] = x.time.str.split(":").apply(lambda t: int(t[0]) * 60 + int(t[1]))
x = x.sort_values(["game_date", "game_id", "qtr", "clock_sec"], ascending=[True, True, True, False]).reset_index(drop=True)
x["row_id"] = np.arange(1, len(x) + 1)
x[["row_id", "game_id", "play_id", "1+ yd into backfield (main)"]].rename(columns={"1+ yd into backfield (main)": "rule1_flag"}).to_csv(f"{OUT}/film_key.csv", index=False)

wb = Workbook()
ws = wb.active
ws.title = "How to chart"
lines = [
    ("Run-blitz film check", True),
    ("Purpose: test the paper's Rule 1 (run-play blitz flag from Big Data Bowl 2020 tracking) against what film shows. The flag is not shown here, so the charting is blind.", False),
    ("", False),
    ("Where to watch", True),
    ("1. Subscribe to NFL+ Premium (includes All-22 coaches film and archived games from the 2009 season on).", False),
    ("2. On NFL.com go to Scores, choose the year, then the week, then the game. Under Replays and Highlights, press play on the All-22 line.", False),
    ("3. Use the end-zone angle for counting rushers and the sideline (All-22) angle to see who was in coverage.", False),
    ("4. Find each play by quarter and game clock (the clock at the start of the play) and confirm with the down, distance and description.", False),
    ("", False),
    ("What to record for each run", True),
    ("Defenders sent: how many defenders attacked across or at the line of scrimmage AT THE SNAP, before reading the play.", False),
    ("Count: every down lineman who rushed, plus any linebacker or defensive back who came downhill at the snap (from depth or a walked-up alignment).", False),
    ("Do NOT count: a linebacker who steps up after reading the run, scrapes to the ball, or fills a gap a beat after the snap; a safety rotating down after the snap.", False),
    ("Blitz (5+ sent): fills itself in from your count, or overwrite with Y/N.", False),
    ("Confidence: High (clear), Medium, Low (angle or replay makes it hard).", False),
    ("If the play cannot be found or the angle is missing, write that in Notes and leave the count blank.", False),
    ("", False),
    ("Sample", True),
    ("Every 1st- and 2nd-down run in 12 random 2017-2019 regular-season games (4 per season), listed in game order. Chart one game at a time.", False),
    ("Before charting everything, open the first game and confirm the All-22 line is there for 2017 games. If it is not, tell Claude and the sample will be rebuilt from 2022+ games.", False),
]
for i, (t, bold) in enumerate(lines, 1):
    c = ws.cell(row=i, column=1, value=t)
    c.font = Font(bold=bold, size=12 if i == 1 else 11)
    c.alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 140

ws2 = wb.create_sheet("Runs to chart")
cols = ["Row", "Date", "Week", "Away", "Home", "Offense", "Defense", "Quarter", "Game clock", "Down", "To go", "Yard line", "Play description",
        "Defenders sent at snap", "Blitz (5+ sent)", "Confidence", "Notes"]
ws2.append(cols)
for c in ws2[1]:
    c.font = Font(bold=True)
    c.fill = PatternFill("solid", fgColor="F3F3F3")
    c.alignment = Alignment(wrap_text=True, vertical="top")
for i, p in enumerate(x.itertuples(), start=2):
    ws2.append([p.row_id, p.game_date, int(p.week), p.away_team, p.home_team, p.posteam, p.defteam, int(p.qtr), p.time, int(p.down),
                int(p.ydstogo), p.yrdln, p.desc, None, f'=IF(N{i}="","",IF(N{i}>=5,"Y","N"))', None, None])
for col, w in zip("ABCDEFGHIJKLMNOPQ", [5, 11, 6, 6, 6, 8, 8, 8, 9, 6, 6, 9, 70, 12, 10, 11, 30]):
    ws2.column_dimensions[col].width = w
for row in ws2.iter_rows(min_row=2, min_col=13, max_col=13):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
dv = DataValidation(type="whole", operator="between", formula1="0", formula2="11", allow_blank=True)
dv2 = DataValidation(type="list", formula1='"High,Medium,Low"', allow_blank=True)
ws2.add_data_validation(dv); ws2.add_data_validation(dv2)
dv.add(f"N2:N{len(x) + 1}"); dv2.add(f"P2:P{len(x) + 1}")
ws2.freeze_panes = "A2"
wb.save(f"{OUT}/run_blitz_film_charting.xlsx")
print(len(x), "runs in", x.game_id.nunique(), "games; flagged share", round(x["1+ yd into backfield (main)"].mean(), 3))
print(x.groupby(["game_date", "away_team", "home_team"]).size().to_string())

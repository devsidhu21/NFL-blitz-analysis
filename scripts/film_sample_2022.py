"""Blind film check of rusher counts on 2022 dropbacks: Next Gen Stats vs FTN, the only season both providers charted.

    python scripts/film_sample_2022.py                      # draw the sample, write the charting workbook and the key
    python scripts/film_sample_2022.py --score charted.xlsx # compare a filled-in workbook with both providers

Sample: 12 random 2022 regular-season games (fixed seed), in random order, so stopping after any finished game still leaves a random
set of games. In each game: every dropback where one provider counted 5+ rushers and the other 4 or fewer, plus (as controls) up to
3 dropbacks both called a blitz and up to 3 neither did. The workbook does not say which plays are which; film_key_2022.csv does.
Outputs: out/film_check/film_check_2022.xlsx, out/film_check/film_key_2022.csv, and with --score film_check_2022_results.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from config import DATA, OUT as _OUT

OUT = f"{_OUT}/film_check"
SEED, GAMES, CONTROLS = 20261225, 12, 3
SHEET, KEY = "Plays to chart", f"{OUT}/film_key_2022.csv"
INPUTS = ["Rushed right away", "Joined late", "Confidence", "Notes"]


def load():
    """2022 regular-season dropbacks with a rusher count from both providers (same sample rules as build_dataset.py)."""
    pbp = pd.read_parquet(f"{DATA}/play_by_play_2022.parquet")
    pbp = pbp.sort_values(["game_id", "order_sequence"])
    snap = pbp.play_type.isin(["run", "pass", "no_play", "qb_kneel", "qb_spike"]) & pbp.down.notna()
    pbp["drive_play"] = snap.groupby([pbp.game_id, pbp.fixed_drive]).cumsum()
    ftn = pd.read_parquet(f"{DATA}/ftn_charting_2022.parquet", columns=["nflverse_game_id", "nflverse_play_id", "n_pass_rushers"])
    ngs = pd.read_parquet(f"{DATA}/pbp_participation_2022.parquet", columns=["nflverse_game_id", "play_id", "number_of_pass_rushers"])
    d = pbp.merge(ftn.set_axis(["game_id", "play_id", "ftn_rushers"], axis=1), on=["game_id", "play_id"], validate="1:1")
    d = d.merge(ngs.set_axis(["game_id", "play_id", "ngs_rushers"], axis=1), on=["game_id", "play_id"], validate="1:1")
    d = d[(d.qb_dropback == 1) & d.epa.notna() & d.down.notna() & ~d.play_type.isin(["qb_spike", "qb_kneel"])
          & (d.ftn_rushers > 0) & (d.ngs_rushers > 0) & (d.season_type == "REG")].copy()
    f, n = d.ftn_rushers >= 5, d.ngs_rushers >= 5
    d["group"] = np.select([f & n, f & ~n, ~f & n], ["both blitz", "only FTN blitz", "only NGS blitz"], "neither blitz")
    return d


def draw(d):
    rng = np.random.default_rng(SEED)
    parts = []
    for order, g in enumerate(rng.choice(sorted(d.game_id.unique()), GAMES, replace=False), 1):
        x = d[d.game_id == g]
        take = [x[x.group.str.startswith("only")].assign(weight=1.0)]
        for c in ["both blitz", "neither blitz"]:
            y = x[x.group == c].sort_values("play_id")
            k = min(CONTROLS, len(y))
            if k:
                take.append(y.iloc[rng.choice(len(y), k, replace=False)].assign(weight=len(y) / k))
        parts.append(pd.concat(take).sort_values("order_sequence").assign(game_order=order))
    s = pd.concat(parts, ignore_index=True)
    s["row"] = np.arange(1, len(s) + 1)
    return s


def header(ws, widths):
    for c, w in zip(ws[1], widths):
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="F3F3F3")
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = "A2"


def write_workbook(s, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "How to chart"
    lines = [
        ("Blitz film check: 2022 pass plays", True),
        ("Purpose: for each play, count the pass rushers yourself. Your counts will be compared with two data providers that sometimes disagree. "
         "The sheet does not show either provider's count, so you are charting blind.", False),
        ("", False),
        ("Finding a play", True),
        ("1. You need NFL+ Premium. NFL Pro (pro.nfl.com) has All-22 film for every game since 2022, with a play search. The Games tab also links each week's scores page.", False),
        ("2. Open the first game on the Games tab and work down. Finish a game before starting the next. You can stop after any finished game and the results still count.", False),
        ("3. Match quarter and game clock first (clock at the snap), then offense, down, distance and yard line. If the film shows no clock, use the drive number and "
         "the play number within that drive; that play number can be off by one or two around penalties.", False),
        ("4. Use the end-zone angle to count rushers and the sideline angle to see who dropped into coverage.", False),
        ("", False),
        ("What to record", True),
        ("Rushed right away: defenders who went after the quarterback from the snap. Count a lineman who loops around on a stunt. Do not count a lineman who drops into coverage.", False),
        ("Joined late: defenders who first covered, spied or waited, and only then went after the quarterback (for example, a linebacker who comes once his back stays in to block, "
         "or anyone chasing a scramble). Enter 0 if there were none.", False),
        ("Blitz fills itself in: Y when five or more rushed right away.", False),
        ("Confidence: High, Medium or Low.", False),
        ("Decide the count from the first second or so after the snap, before the result. If you can't find the play or can't tell, leave the counts blank and say why in Notes.", False),
    ]
    for i, (t, bold) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = Font(bold=bold, size=12 if i == 1 else 11)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 130

    n = len(s) + 1
    wg = wb.create_sheet("Games")
    wg.append(["Game", "Date", "Week", "Away", "Home", "Plays to chart", "Plays done", "Week's scores page"])
    for i, (o, x) in enumerate(s.groupby("game_order"), 2):
        g = x.iloc[0]
        url = f"https://www.nfl.com/scores/2022/week-{int(g.week)}"
        wg.append([o, g.game_date, int(g.week), g.away_team, g.home_team, len(x),
                   f"=COUNTIFS('{SHEET}'!$B$2:$B${n},A{i},'{SHEET}'!$P$2:$P${n},\">=0\")", url])
        wg.cell(row=i, column=8).hyperlink = url
    header(wg, [7, 12, 7, 7, 7, 10, 10, 44])

    wp = wb.create_sheet(SHEET)
    wp.append(["Row", "Game", "Week", "Away", "Home", "Offense", "Defense", "Quarter", "Game clock", "Down", "To go", "Yard line",
               "Drive of game", "Play of drive", "Play description"] + INPUTS[:2] + ["Blitz (5+)"] + INPUTS[2:])
    for i, p in enumerate(s.itertuples(), 2):
        wp.append([p.row, p.game_order, int(p.week), p.away_team, p.home_team, p.posteam, p.defteam, int(p.qtr), p.time, int(p.down),
                   int(p.ydstogo), p.yrdln, int(p.fixed_drive), int(p.drive_play), p.desc, None, None, f'=IF(P{i}="","",IF(P{i}>=5,"Y","N"))'])
        wp.cell(row=i, column=15).alignment = Alignment(wrap_text=True, vertical="top")
        for c in (16, 17, 19, 20):
            wp.cell(row=i, column=c).fill = PatternFill("solid", fgColor="FFF8DC")
    header(wp, [5, 6, 6, 6, 6, 8, 8, 8, 8, 6, 6, 9, 8, 8, 70, 10, 8, 8, 11, 30])
    count = DataValidation(type="whole", operator="between", formula1="0", formula2="11", allow_blank=True)
    conf = DataValidation(type="list", formula1='"High,Medium,Low"', allow_blank=True)
    wp.add_data_validation(count)
    wp.add_data_validation(conf)
    count.add(f"P2:Q{n}")
    conf.add(f"S2:S{n}")
    wb.save(path)


def score(path):
    """Share of plays where film sides with each provider's blitz / no-blitz call, with a 95% interval from resampling games."""
    k = pd.read_csv(KEY)
    c = pd.read_excel(path, sheet_name=SHEET)
    x = k.merge(c[["Row"] + INPUTS], left_on="row", right_on="Row", validate="1:1")
    x = x[x[INPUTS[0]].notna()].copy()
    if x.empty:
        sys.exit("No plays charted yet.")
    now, late = x[INPUTS[0]].astype(float), x[INPUTS[1]].fillna(0).astype(float)
    off = x.group.str.startswith("only")
    subsets = [("disagreements", off), ("only NGS blitz", x.group == "only NGS blitz"), ("only FTN blitz", x.group == "only FTN blitz"),
               ("disagreements, sack", off & (x.sack == 1)), ("disagreements, no sack", off & (x.sack == 0)),
               ("disagreements, high confidence", off & (x.Confidence == "High")),
               ("controls: both blitz", x.group == "both blitz"), ("controls: neither blitz", x.group == "neither blitz"),
               ("all dropbacks (weighted)", off | True)]
    rng, rows = np.random.default_rng(SEED), []
    for rule, film in [("rushed right away", now >= 5), ("including late rushers", now + late >= 5)]:
        for provider in ["ftn", "ngs"]:
            hit = (film == (x[f"{provider}_rushers"] >= 5)) * x.weight
            for name, m in subsets:
                if not m.any():
                    continue
                t = pd.DataFrame({"g": x.game_id, "h": hit, "w": x.weight})[m].groupby("g")[["h", "w"]].sum().to_numpy()
                b = t[rng.integers(0, len(t), (4000, len(t)))].sum(axis=1)
                lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]) if len(t) > 1 else (np.nan, np.nan)
                rows.append({"film_rule": rule, "provider": provider.upper(), "plays_in": name, "plays": int(m.sum()), "games": len(t),
                             "film_agrees": t[:, 0].sum() / t[:, 1].sum(), "ci_low": lo, "ci_high": hi})
    r = pd.DataFrame(rows)
    r.to_csv(f"{OUT}/film_check_2022_results.csv", index=False)
    print(r.round(3).to_string(index=False))


def main():
    os.makedirs(OUT, exist_ok=True)
    if "--score" in sys.argv:
        return score(sys.argv[sys.argv.index("--score") + 1])
    d = load()
    s = draw(d)
    write_workbook(s, f"{OUT}/film_check_2022.xlsx")
    s[["row", "game_order", "game_id", "play_id", "group", "ftn_rushers", "ngs_rushers", "sack", "weight"]].to_csv(KEY, index=False)
    print(f"{len(d)} dropbacks in {d.game_id.nunique()} games; sampled {len(s)} plays in {s.game_id.nunique()} games")
    print(s.groupby("group").size().to_string())


if __name__ == "__main__":
    main()

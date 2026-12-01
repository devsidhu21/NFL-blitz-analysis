"""Download the public nflverse files the analysis uses into data/ (or $NFL_DATA).

    python download_data.py            # everything the pipeline needs (about 260 MB)
    python download_data.py --check    # list what is present and what is missing

Files come from the nflverse data releases (https://github.com/nflverse/nflverse-data/releases):
  pbp                play_by_play_{2016..2026}.parquet        nflfastR play-by-play (EPA, success)
  pbp_participation  pbp_participation_{2016..2025}.parquet   NGS (2016-2022) / FTN (2023+) participation:
                                                              personnel, formation, rusher counts, pressure, coverage
  ftn_charting       ftn_charting_{2022..2026}.parquet        FTN Data charting: pass rushers, blitzers, box, play action
  nextgen_stats      ngs_passing.parquet                      NFL Next Gen Stats passing (time to throw)

Credit "FTN Data via nflverse" and "NFL NextGenStats via nflverse" in anything you publish (see README).
The Big Data Bowl files used in run_blitz/ come from Kaggle under each competition's rules and are not downloaded here.
"""
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from config import DATA  # noqa: E402

REL = "https://github.com/nflverse/nflverse-data/releases/download"
FILES = ([("pbp", f"play_by_play_{y}.parquet") for y in range(2016, 2027)]
         + [("pbp_participation", f"pbp_participation_{y}.parquet") for y in range(2016, 2026)]
         + [("ftn_charting", f"ftn_charting_{y}.parquet") for y in range(2022, 2027)]
         + [("nextgen_stats", "ngs_passing.parquet")])


def main():
    os.makedirs(DATA, exist_ok=True)
    check = "--check" in sys.argv
    missing = []
    for tag, name in FILES:
        path = os.path.join(DATA, name)
        if os.path.exists(path):
            print(f"ok       {name}")
            continue
        if check:
            print(f"missing  {name}")
            missing.append(name)
            continue
        print(f"download {name}")
        tmp = path + ".part"
        urllib.request.urlretrieve(f"{REL}/{tag}/{name}", tmp)
        os.replace(tmp, path)
    if check:
        print(f"\n{len(FILES) - len(missing)} of {len(FILES)} files present in {DATA}")


if __name__ == "__main__":
    main()

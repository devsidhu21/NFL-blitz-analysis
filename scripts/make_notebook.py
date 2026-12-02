"""Build the Colab fact-check notebook: embeds the claims list and factcheck_paper.py so it runs with no other files."""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import json
import os

OUT = _OUT
claims = open(f"{OUT}/paper_claims.csv").read()
examples = open(f"{OUT}/paper_claims_qb_examples.csv").read()
script = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "factcheck_paper.py")).read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Fact-check: "When to Send Pressure" (NFL blitz paper draft)

This notebook re-derives **every number printed in the paper draft** from the raw public data and tells you whether each one matches.

**How to run:** in Google Colab choose **Runtime → Run all**. It downloads about 260 MB of nflverse data and takes roughly 10 to 15 minutes. Nothing to install. To also check the run-play numbers (paper Sections 1.6 and 5.2), upload the Big Data Bowl 2020 `train.csv` from Kaggle to the notebook's files before running; without it those numbers show as not recomputed and everything else is still checked.

**What it does**
1. Downloads the raw files (nflverse play-by-play, FTN charting, participation, Next Gen Stats passing) from the nflverse GitHub releases.
2. Rebuilds the dropback data set with code written separately from the analysis scripts (it shares no code with them).
3. Recomputes each of the 798 numbers in the paper plus the 50 quarterback-season labels named in Section 4.2, formats each the way the paper prints it, and marks it **PASS** if the text matches exactly.
4. Compares a few figures with what other people have published (FTN team blitz rates, ESPN's Next Gen Stats time to throw).

**How to read the result**
- **PASS**: the number in the paper equals an independent recomputation, at the precision the paper prints.
- **FAIL**: compare `paper_value` and `recomputed_value`. A difference only in the last printed digit is a rounding edge, not an error in substance; anything bigger is a real discrepancy.

**What this cannot check**: choices of definition (for example, that a blitz means 5+ rushers) and statements quoted from outside sources. The last section lists those with links so you can check them by hand.

**Data snapshot**: 2016-2025 plus 2026 games played through November 26, 2026; 2026 quarterback labels use Weeks 1-11. The script applies these cut-offs itself, so games played later do not change the check. If nflverse ever re-releases older play-by-play with a new EPA model, EPA-based numbers could move slightly while counts and rates should still match.
"""),
    md("## 1. The list of numbers to check\nEach row is one number in the paper: a key saying what it is, the section, how it is formatted, its unrounded value and the text as printed."),
    code("claims_csv = r'''" + claims + "'''\nopen('paper_claims.csv', 'w').write(claims_csv)\n\nexamples_csv = r'''" + examples + "'''\nopen('paper_claims_qb_examples.csv', 'w').write(examples_csv)\n\nimport pandas as pd\npd.read_csv('paper_claims.csv').head(10)"),
    md("## 2. The independent recomputation\nThis cell saves the checking script to a file. Read it to see exactly how each number is built from the raw data."),
    code("%%writefile factcheck_paper.py\n" + script),
    md("## 3. Run it"),
    code("!python factcheck_paper.py paper_claims.csv paper_claims_qb_examples.csv"),
    md("## 4. Look at the results\nThe summary counts PASS and FAIL by section. The second table lists any mismatch. The last line shows how to look up any number."),
    code("""import pandas as pd
pd.set_option('display.max_colwidth', 80)
r = pd.read_csv('factcheck_report.csv')
display(r.groupby(['section', 'status']).size().unstack(fill_value=0))
bad = r[r.status != 'PASS']
print(f"{(r.status == 'PASS').sum()} of {len(r)} match.")
display(bad if len(bad) else 'No mismatches.')"""),
    code("""# Look up any number: change the text in quotes to a word from the key, e.g. 'Under center', '3rd & 10+', 'Mobile', 'joint_model'
r[r.key.str.contains('3rd & 10+', regex=False)][['section', 'key', 'paper_says', 'recomputed', 'status']]"""),
    md("""
## 5. Checks to do by hand

The code confirms the arithmetic and the data handling. These items need a person:

**Statements quoted from outside sources** (open the link and find the figure):
- Opta Analyst (Nov 11, 2026): 42.7% blitz rate with the QB under center vs 31.5% in shotgun in 2026. https://theanalyst.com/articles/nfl-blitz-rate-minnesota-vikings-brian-flores
- NFL.com Next Gen Stats: chip blocks on 26.8% of pass plays in 2025, up from 21.3% in 2023. https://www.nfl.com/_amp/the-secret-weapon-nfl-offenses-are-using-to-buy-qbs-an-extra-half-second
- FTN: 2023 and 2024 team blitz rates (compared in the output above). https://ftnfantasy.com/?p=157159
- PFF: an inside linebacker rushing in place of an outside linebacker counts as a blitz in PFF charting. https://www.pff.com/team-blitzing/
- Sharp Football Analysis (Oct 22, 2021): defenses avoid blitzing quarterbacks who release the ball quickly. https://www.sharpfootballanalysis.com/?p=44407
- ESPN: Tagovailoa's 2.36-second time to throw was the NFL's fastest in 2023. https://global.espn.com/nfl/story/_/id/39493805/four-ways-dolphins-qb-tua-tagovailoa-improve-2024
- Seth (2023): sacks carry most of pressure's value. https://wsb.wharton.upenn.edu/wp-content/uploads/2023/12/Seth_2023_A.pdf
- Definitions of simulated pressure, fire zone, Cover 0, sight adjustments and blitz pickup: USA Football, Wikipedia and Football Nation links in the paper's source list.
- Academic citations: Chiappori, Levitt and Groseclose (2002, AER); Kovash and Levitt (2009, NBER WP 15347); Bundrick (2024). Check authors, year and title against the links in the paper.

**Judgment calls to review** (not errors if you disagree, but a reviewer may ask):
- A blitz is 5+ pass rushers (FTN's definition). PFF counts by who rushes instead.
- Rusher counts come from Next Gen Stats for 2016-2021 and FTN for 2022-2026; they disagree on 13% of 2022 plays.
- Before 2023, participation data leaves pressure blank on sacks; sacks are counted as pressures.
- Quarterback archetypes: mobile = top 30% of mobility, quick release = below-median time to throw, among QB-seasons with 150+ dropbacks.
- Regression controls: situation cells (down-and-distance group by field position, score margin and quarter), with standard errors clustered by game.

The fact-check log in the Google Drive folder records the results of these hand checks and every correction made so far.
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"},
                                   "colab": {"name": "nfl blitz paper fact-check.ipynb", "provenance": []}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(f"{OUT}/nfl_blitz_paper_factcheck.ipynb", "w"), indent=1)
print("notebook cells:", len(cells))

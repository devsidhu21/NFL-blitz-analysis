"""Write the analysis tables to a formatted .xlsx workbook for the Sheets artifact."""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

OUT = _OUT
XLSX = f"{OUT}/nfl_blitz_data_tables_v4.xlsx"

RENAME = {
    "dd": "Down & distance", "coarse": "Situation", "season": "Season", "defteam": "Defense",
    "dropbacks": "Dropbacks", "blitzes": "Blitzes", "blitz_rate": "Blitz rate",
    "epa_blitz": "EPA/play vs blitz", "epa_no_blitz": "EPA/play vs no blitz",
    "blitz_edge": "Blitz edge (EPA saved)", "edge_se": "Edge std. error",
    "edge_ci_low": "Edge 95% CI low", "edge_ci_high": "Edge 95% CI high",
    "success_blitz": "Success rate vs blitz", "success_no_blitz": "Success rate vs no blitz",
    "first_down_rate_blitz": "1st-down/TD rate vs blitz", "first_down_rate_no_blitz": "1st-down/TD rate vs no blitz",
    "sack_rate_blitz": "Sack rate vs blitz", "sack_rate_no_blitz": "Sack rate vs no blitz",
    "pressure_rate_blitz": "Pressure rate vs blitz", "pressure_rate_no_blitz": "Pressure rate vs no blitz",
    "int_rate_blitz": "INT rate vs blitz", "int_rate_no_blitz": "INT rate vs no blitz",
    "explosive_rate_blitz": "Explosive (20+) rate vs blitz", "explosive_rate_no_blitz": "Explosive (20+) rate vs no blitz",
    "time_to_throw_blitz": "Time to throw vs blitz (s)", "time_to_throw_no_blitz": "Time to throw vs no blitz (s)",
    "ydstogo": "Yards to go", "rush_type": "Rush type", "plays": "Plays", "share": "Share of dropbacks",
    "epa": "EPA/play", "success": "Success rate", "first_down_rate": "1st-down/TD rate", "sack_rate": "Sack rate",
    "pressure_rate": "Pressure rate", "int_rate": "INT rate", "explosive_rate": "Explosive (20+) rate",
    "time_to_throw": "Time to throw (s)", "off_pers_grp": "Offensive personnel", "formation2": "Formation",
    "feature": "Pre-snap feature / situation", "value": "Value", "box": "Defenders in box",
    "def_pkg": "Defensive package", "blitz": "Rush", "coverage": "Coverage", "man_zone": "Man/zone",
    "share_within_rush": "Share of rush type", "league_edge": "League edge (same season & situation)",
    "shrink_weight": "Shrink weight", "blitz_edge_shrunk": "Blitz edge, shrunk (EB)",
    "outcome": "Outcome", "bucket": "Situation", "blitz_coef": "Blitz coefficient", "se": "Std. error (clustered by game)",
    "p_value": "p-value", "ci_low": "95% CI low", "ci_high": "95% CI high", "n": "N",
    "team_seasons": "Team-seasons (10+ blitzes)", "weighted_corr_rate_vs_edge": "Weighted corr: blitz rate vs edge",
    "slope_edge_per_1.0_blitz_rate": "Slope: edge per +100 pts blitz rate", "mean_blitz_rate": "Mean blitz rate",
    "sd_blitz_rate": "SD of blitz rate",
    "form": "Formation", "off_cls": "Personnel class", "def_cls": "Defensive package", "rt": "Rush type", "era": "Charting era",
    "edge": "Blitz edge (EPA saved)", "look": "Look", "extra_blitz_edge": "Blitz edge (baseline) or change vs baseline",
    "coding": "Blitz coded by", "agreement_with_other_coding": "Plays where NGS and FTN agree",
    "first_down_blitz": "1st-down/TD rate vs blitz", "first_down_no_blitz": "1st-down/TD rate vs no blitz",
    "pressure_blitz": "Pressure rate vs blitz", "pressure_no_blitz": "Pressure rate vs no blitz",
    "sack_blitz": "Sack rate vs blitz", "sack_no_blitz": "Sack rate vs no blitz",
    "explosive_blitz": "Explosive (20+) rate vs blitz", "explosive_no_blitz": "Explosive (20+) rate vs no blitz",
    "int_blitz": "INT rate vs blitz", "int_no_blitz": "INT rate vs no blitz",
    "ttt_blitz": "Time to throw vs blitz (s)", "ttt_no_blitz": "Time to throw vs no blitz (s)", "ttt": "Time to throw (s)",
    "pressure": "Pressure rate", "sack": "Sack rate", "explosive": "Explosive (20+) rate",
    "archetype": "QB archetype", "arch_prev": "QB archetype (previous season)", "qb_seasons": "QB-seasons",
    "scramble_blitz": "Scramble rate vs blitz", "scramble_no_blitz": "Scramble rate vs no blitz",
    "qb_name": "Quarterback", "qb_id": "GSIS id", "scrambles": "Scrambles", "designed_runs": "Designed QB runs",
    "mobility": "Mobility rate (runs + scrambles share)", "adot": "Avg intended air yards", "mobile": "Mobile",
    "quick": "Quick release", "spec": "Model", "situation": "Situation", "blitz_edge_or_change": "Blitz edge (baseline) or change vs quick-release pocket passer",
    "mobility_cut_70th_pct": "Mobile cut-off (70th pct mobility rate)", "time_to_throw_median": "Quick-release cut-off (median time to throw, s)",
    "qualifying_qb_seasons": "QB-seasons with 150+ dropbacks", "version": "Version", "extra_blitz_rate": "Extra blitz rate vs quick-release pocket passer",
    "section": "Paper section", "key": "Number (key)", "paper_says": "Paper says", "recomputed": "Independent recomputation", "status": "Check",
    "paper_value": "Paper value (unrounded)", "recomputed_value": "Recomputed value (unrounded)",
    "ngs_rushers": "Next Gen Stats rushers", "p_ftn_blitz": "Share FTN called a blitz (all 2022 overlap)",
    "p_early_downs": "Share FTN called a blitz: 1st-2nd down", "p_late_downs": "Share FTN called a blitz: 3rd-4th down",
    "p_weeks_1_9": "Share FTN called a blitz: Weeks 1-9", "p_weeks_10_plus": "Share FTN called a blitz: Weeks 10+",
    "subset": "2022 plays", "ftn_blitz_rate": "FTN blitz rate", "translated_rate": "Translated Next Gen Stats blitz rate",
    "sample": "Sample", "edge_2016_2021": "Blitz edge 2016-2021 (EPA saved)", "change_in_edge_2022_2026": "Change in edge, 2022-2026 vs 2016-2021",
    "se_change": "Std. error of change (clustered by game)", "p_change": "p-value of change",
    "source": "Rusher count from", "blitz_rate_as_charted": "Blitz rate as charted", "blitz_rate_one_definition": "Blitz rate, one definition (FTN's)",
    "controls": "Controls", "definition": "Blitz definition", "edge_all": "Blitz edge, all dropbacks", "se_all": "Std. error, all", "p_all": "p-value, all",
}
PCT_HINTS = ("rate", "Share", "share")
EPA_HINTS = ("EPA", "edge", "Edge", "coefficient", "CI", "error", "Slope", "corr")

SHEETS = [
    ("League by down & distance", "league_by_down_distance"),
    ("League by situation", "league_by_coarse_bucket"),
    ("3rd down by yards to go", "third_down_by_yards_to_go"),
    ("Rush type (2022-25)", "rush_type_overall"),
    ("Rush type by situation", "rush_type_by_bucket"),
    ("Offensive personnel", "offense_personnel"),
    ("Personnel by situation", "personnel_by_bucket"),
    ("Formation", "formation"),
    ("Formation by situation", "formation_by_bucket"),
    ("Pre-snap features", "presnap_features"),
    ("Defenders in box", "defenders_in_box"),
    ("Defensive package", "defense_package"),
    ("Coverage behind rush", "coverage_behind_rush"),
    ("Man-zone by situation", "man_zone_by_bucket"),
    ("Season trend", "league_by_season"),
    ("League by situation by era", "league_by_situation_by_era"),
    ("Down & distance by era", "league_by_down_distance_by_era"),
    ("Bridge 2022 NGS vs FTN", "bridge_2022_ngs_vs_ftn"),
    ("Season by situation", "season_by_coarse_bucket"),
    ("Regression-adjusted", "regression_adjusted"),
    ("Equilibrium check", "equilibrium_cross_team"),
    ("Team summary by season", "team_summary_wide"),
    ("Team overall by season", "team_season_overall"),
    ("Team x situation (EB)", "team_season_by_coarse_bucket"),
    ("Team x down & distance", "team_season_by_down_distance"),
    ("Team pooled 2016-26", "team_pooled_by_coarse_bucket"),
]

PAPER = [
    ("Paper - by formation", "paper/by_formation"),
    ("Paper - formation by era", "paper/by_formation_by_era"),
    ("Paper - by personnel class", "paper/by_offense_class"),
    ("Paper - by def package", "paper/by_defense_package"),
    ("Paper - personnel x formation", "paper/offense_x_formation"),
    ("Paper - rush type x formation", "paper/rush_type_by_formation"),
    ("Paper - rush type x personnel", "paper/rush_type_by_offense_class"),
    ("Paper - joint model", "paper/joint_model"),
]

QB = [
    ("QB - archetype cut-offs", "qb/archetype_cutoffs"),
    ("QB - season profiles", "qb/qb_season_profiles_sorted"),
    ("QB - blitz by archetype", "qb/blitz_by_archetype"),
    ("QB - archetype by era", "qb/blitz_by_archetype_by_era"),
    ("QB - archetype by situation", "qb/blitz_by_archetype_by_situation"),
    ("QB - who gets blitzed", "qb/selection_all_versions"),
    ("QB - edge with QB controls", "qb/robustness_qb_controls"),
    ("QB - edge by type in-game", "qb/blitz_x_archetype_within_game"),
    ("QB - last season's label", "qb/blitz_by_prior_season_archetype"),
    ("QB - label flip rates", "qb/archetype_flip_rates"),
    ("QB - continuous models", "qb/continuous_qb_models"),
]

DEFS = [
    ("Def - translation table", "definitions/translation_table"),
    ("Def - translation stability", "definitions/translation_stability_tidy"),
    ("Def - eras, one definition", "definitions/eras_one_definition"),
    ("Def - era change test", "definitions/era_change_test"),
    ("Def - seasons, one definition", "definitions/season_trend_one_definition"),
    ("Def - situations, one def", "definitions/situations_one_definition"),
    ("Def - who-rushes check", "definitions/who_rushes_check_tidy"),
    ("Off - run flag vs pass blitz", "offense/run_flag_vs_pass_blitz_by_situation_tidy"),
    ("Off - run flag validity", "offense/run_flag_validity_tidy"),
    ("Off - run flag by result", "offense/run_flag_by_result_tidy"),
    ("Off - run-pass game 2017-19", "offense/game_matrix_2017_2019_tidy"),
    ("Off - pass designs 2022-26", "offense/pass_designs_2022_2026_tidy"),
    ("Off - anticipation 2022-26", "offense/anticipation_2022_2026_tidy"),
    ("Off - man-zone calls 2023-25", "offense/man_zone_calls_2023_2025_tidy"),
    ("Off - edge by coverage", "offense/blitz_edge_by_coverage_2023_2025_tidy"),
    ("Off - design x call 2023-25", "offense/design_by_call_2023_2025_tidy"),
    ("Eq - third down side by side", "eq/third_down_side_by_side"),
    ("Eq - serial correlation", "eq/serial_correlation"),
    ("Eq - predictability", "eq/predictability"),
    ("Eq - predictability thirds", "eq/predictability_terciles"),
    ("Eq - out of sample", "eq/out_of_sample"),
    ("Eq - out-of-sample cells", "eq/out_of_sample_cells"),
    ("Eq - win probability", "eq/win_probability"),
    ("Eq - propensity weighting", "eq/propensity_weighting"),
    ("Lead - 2022 provider check", "lead/provider_check_2022"),
    ("Lead - 2022 disagreements", "lead/provider_disagreements_2022"),
    ("Lead - situations", "lead/situations"),
    ("Lead - win probability", "lead/win_probability"),
    ("Lead - propensity weighting", "lead/propensity_weighting"),
    ("Lead - joint look model", "lead/joint_model"),
    ("Lead - quarterback", "lead/quarterback"),
    ("Team - value of blitz rate", "team/rate_value"),
    ("Team - what a blitz trades", "team/trade"),
    ("Team - do splits repeat", "team/repeatability"),
    ("Team - true spread", "team/true_spread"),
    ("Team - simulated pressure", "team/simulated_pressure"),
    ("Team - how drives end", "team/drive_points"),
    ("Team - opponents", "team/opponents"),
    ("Decision matrix (all views)", "decision/matrix_long"),
    ("Fact-check - paper numbers", "factcheck_report"),
]


OFF_LABELS = {
    "situation": "Situation", "runs": "Runs", "dropbacks": "Dropbacks", "run_flag_rate": "Run-flag rate (runs)", "pass_blitz_rate": "Pass-blitz rate (dropbacks)",
    "test": "Check", "n": "N", "estimate": "Estimate", "se": "Std. error", "p_value": "p-value", "result": "Run result", "flag_rate": "Run-flag rate",
    "plays": "Plays", "pass_share": "Pass share", "n_run_blitz": "Runs, flagged", "n_run_no": "Runs, not flagged", "n_pass_blitz": "Dropbacks, blitz",
    "n_pass_no": "Dropbacks, no blitz", "epa_run_blitz": "EPA, run vs blitz", "epa_run_no": "EPA, run vs no blitz", "epa_pass_blitz": "EPA, pass vs blitz",
    "epa_pass_no": "EPA, pass vs no blitz", "edge_run": "Blitz edge on runs (upper bound)", "se_run": "Std. error, run edge", "p_run": "p-value, run edge",
    "edge_pass": "Blitz edge on passes", "se_pass": "Std. error, pass edge", "p_pass": "p-value, pass edge", "edge_all": "Blitz edge, all plays (upper bound)",
    "se_all": "Std. error, all-plays edge", "p_all": "p-value, all-plays edge", "break_even_run_edge": "Break-even edge on runs",
    "pass_advantage": "Offense's EPA gain from passing", "se_pass_adv": "Std. error, gain from passing", "p_pass_adv": "p-value, gain from passing",
    "design": "Pass design", "share": "Share", "blitz_rate": "Blitz rate", "epa_blitz": "EPA vs blitz", "epa_no_blitz": "EPA vs no blitz",
    "pressure_blitz": "Pressure rate vs blitz", "pressure_no_blitz": "Pressure rate vs no blitz", "edge": "Blitz edge, adjusted", "ci_low": "CI low", "ci_high": "CI high",
    "mean_outcome": "Base rate", "tendency_sd": "SD of tendency (share)", "effect_per_10_points": "Change in rate per 10 points of opponent's earlier rate",
    "se_per_10_points": "Std. error of change", "call": "Defense's call", "epa": "EPA", "pressure": "Pressure rate", "sack": "Sack rate",
    "explosive": "Explosive rate (20+)", "epa_vs_no_blitz_zone": "EPA vs no blitz zone, adjusted", "coverage": "Coverage",
}


def prepare_offense_tables():
    """Tidy, labeled versions of the offense-side outputs for the workbook."""
    o = f"{OUT}/offense"
    for name in ["run_flag_vs_pass_blitz_by_situation", "run_flag_validity", "run_flag_by_result", "game_matrix_2017_2019", "pass_designs_2022_2026",
                 "anticipation_2022_2026", "man_zone_calls_2023_2025", "blitz_edge_by_coverage_2023_2025", "design_by_call_2023_2025"]:
        t = pd.read_csv(f"{o}/{name}.csv")
        if name == "design_by_call_2023_2025":
            t.columns = ["Pass design"] + [("EPA, " if c.startswith("mean|") else "Plays, ") + c.split("|")[1] for c in t.columns[1:]]
        else:
            t = t.rename(columns=OFF_LABELS)
        t.to_csv(f"{o}/{name}_tidy.csv", index=False)


def prepare_definition_tables():
    """Tidy versions of the definition outputs for the workbook."""
    d = f"{OUT}/definitions"
    pd.read_csv(f"{d}/translation_stability.csv").rename(columns={"plays": "subset"}).to_csv(f"{d}/translation_stability_tidy.csv", index=False)
    w = pd.read_csv(f"{d}/who_rushes_check.csv")
    w.columns = [c.replace("edge_", "Blitz edge, ").replace("se_", "Std. error, ").replace("p_", "p-value, ") if c not in ("edge_all", "se_all", "p_all") else c for c in w.columns]
    w.to_csv(f"{d}/who_rushes_check_tidy.csv", index=False)



def prepare_qb_tables():
    """Tidy versions of the QB outputs for the workbook."""
    q = f"{OUT}/qb"
    p = pd.read_csv(f"{q}/qb_season_profiles.csv")
    p = p[["qb_name", "season", "qb_id", "archetype", "dropbacks", "scrambles", "designed_runs", "mobility", "ttt", "adot"]]
    p.sort_values(["season", "dropbacks"], ascending=[True, False]).to_csv(f"{q}/qb_season_profiles_sorted.csv", index=False)
    arch = ["Pocket passer, holds the ball", "Mobile, quick release", "Mobile, extends plays", "Backup / low volume"]
    rows = []
    a = pd.read_csv(f"{q}/selection_blitz_rate_by_archetype.csv")
    for r in a.itertuples():
        rows.append([r.archetype_vs_pocket_quick, "Same situation and defense", r.Estimate, r._3, r._5])
    b = pd.read_csv(f"{q}/selection_with_qb_quality.csv")
    for r in b.itertuples():
        if r.Coefficient.startswith("arch_"):
            rows.append([arch[int(r.Coefficient.split("_")[1]) - 1], "+ QB's season EPA per dropback", r.Estimate, r._3, r._5])
    c = pd.read_csv(f"{q}/selection_prior_season_archetype.csv")
    for r in c.itertuples():
        rows.append([r.archetype_prev_season, "Using last season's archetype", r.Estimate, r._3, r._5])
    pd.DataFrame(rows, columns=["archetype", "version", "extra_blitz_rate", "se", "p_value"]).to_csv(f"{q}/selection_all_versions.csv", index=False)

ABOUT = [
    ["NFL blitz research: data tables"],
    [""],
    ["Sample", "220,088 QB dropbacks (incl. sacks, scrambles, accepted-penalty plays), 2016 through November 26, 2026 (2026: Weeks 1-11 and the four Week 12 games played Nov 25-26), regular season + playoffs, with a pass-rusher count."],
    ["Charting eras", "Rusher counts: NFL Next Gen Stats for 2016-2021, FTN Data for 2022-2026. On 2022 plays charted by both, they agree on blitz vs no blitz 86.9% of the time; NGS calls 26.9% blitzes, FTN 20.2%. Do not compare blitz rates across 2021-2022 (see Bridge 2022 and the by-era tabs)."],
    ["Blitz", "5 or more pass rushers (FTN n_pass_rushers). Matches FTN's published team blitz rates within 0.4 points for all 8 teams FTN listed for 2024, and within 1.4 points for 2023 (see Validation tab)."],
    ["Rush types", "Drop 8 = 3 or fewer rushers; sim pressure = 4 rushers including at least one non-traditional rusher (FTN n_blitzers > 0); 5-man; 6+. Rush-type tables use 2022-2025 only (who rushes is charted only by FTN, and FTN's 2026 file does not separate simulated pressures)."],
    ["EPA", "nflfastR expected points added, offense's point of view. Lower = better for the defense."],
    ["Blitz edge", "EPA/play when not blitzing minus EPA/play when blitzing. Positive = blitzing allowed fewer expected points in that situation."],
    ["Success rate", "nflfastR success (EPA > 0)."],
    ["1st-down/TD rate", "Share of dropbacks that gained a first down (incl. by penalty) or an offensive TD."],
    ["Pressure, coverage, personnel", "From nflverse participation data (NFL Next Gen Stats for 2016-2022, FTN Data for 2023-2025). Not available for 2026. Personnel counts fullbacks as backs (21 = RB + FB + 1 TE). Before 2023, pressure and coverage are blank on sacks: sacks are counted as pressures, and coverage tables use 2023-2025 only."],
    ["Shrunk edge (EB)", "Empirical-Bayes estimate: each team-season's edge pulled toward the league value for that season and situation in proportion to its noise. A shrink weight of 0 means the team's edge cannot be told apart from noise."],
    ["Regression-adjusted", "OLS with offense-season and defense-season fixed effects, situation x field position x score x quarter cells, and yards to go; standard errors clustered by game. Coefficient is the blitz effect (negative EPA = blitz better for defense)."],
    ["QB archetypes", "Per QB-season. Mobility = (scrambles + designed QB runs) / (dropbacks + designed QB runs), from play-by-play (kneels excluded). Release speed = NFL Next Gen Stats average time to throw (snap to throw, pass attempts, sacks excluded). Among QB-seasons with 150+ dropbacks: mobile = top 30% mobility; quick release = below-median time to throw. Under 150 dropbacks = backup / low volume. 2026 uses Weeks 1-11."],
    ["QB label buffer", "Within 1.5 points of the mobility cut-off or 0.05 s of the time-to-throw median, a QB keeps the side he was on the season before (if that season also qualified); a second straight season on the other side switches him. 'archetype' is the buffered label used throughout; 'archetype_raw' uses the cut-offs alone. 'QB - label flip rates' compares how often each changes between back-to-back seasons."],
    ["QB continuous models", "'QB - continuous models': mobility (per 5 points) and time to throw (per 0.1 s), centered on the cut-offs, instead of archetype groups; selection with defense-season + situation cell FE, edge with offense-game + situation cell FE; qualifying QB-seasons only."],
    ["Lead sample (2022-2026)", "'Lead - ...' tabs (lead_sample.py): the paper's headline, third-down, late-game, quarterback and many-comparisons results on seasons FTN charted throughout. The provider check compares the blitz effect on the same 2022 plays using FTN's call and the translated Next Gen Stats count; the translated count overstates what a blitz does, so tabs that pool 2016-2021 may be too favorable to the blitz. In 'Lead - situations', blitz_effect is blitz minus no blitz; the edge is its negative."],
    ["Further equilibrium tests", "'Eq - ...' tabs (paper Sections 4.7 and 6, equilibrium_tests.py): third-down EPA, conversion, sack and explosive effects (one definition, offense-game + cell FE); serial correlation of each provider's own calls (defense-season or defense-game + cell FE, with a 20-shuffle placebo, seed 2026); a pre-snap logistic model of the 2022-2025 FTN call (season-out predictions) and the edge by predicted probability; situation-by-score cells picked on 2016-2023 and checked on 2024-2026; win probability added in the 4th quarter within 8 points; propensity weighting on 2016-2025 calls as charted. Edge = EPA (or WPA) without a blitz minus with one; effects on rates are blitz minus no blitz."],
    ["Decision matrix", "'Decision matrix (all views)' (paper Section 7, decision_matrix.py): blitz edge for each situation x QB archetype cell on 2022-2026, for every formation x score filter. shrunk_edge pulls a thin cell toward its situation (main matrix) or toward the main matrix's cell (filtered views) by empirical Bayes; lean = Blitz above +0.02, Don't blitz below -0.02, otherwise Mix; Firm = passes a 10% Benjamini-Hochberg rate within its matrix; Too few plays = under 150 expected blitzes."],
    ["QB controls", "'QB - edge with QB controls' re-estimates the blitz edge with (a) offense-season + defense-season fixed effects, (b) + QB-season fixed effects, (c) offense-game fixed effects; all with situation x field position x score x quarter cells and yards to go; standard errors clustered by game."],
    ["Limitation", "Blitzes are only charted on dropbacks, so these tables cannot show what a blitz does against a called run."],
    [""],
    ["Sources", "nflverse play-by-play (nflfastR): https://github.com/nflverse/nflverse-data/releases/tag/pbp"],
    ["", "FTN Data charting via nflverse (CC-BY-SA 4.0; attribution: FTN Data via nflverse): https://nflreadr.nflverse.com/articles/dictionary_ftn_charting.html"],
    ["", "nflverse participation data (2022: credit NFL NextGenStats via nflverse; 2023+: FTN Data via nflverse): https://nflreadr.nflverse.com/reference/load_participation.html"],
    ["", "NFL Next Gen Stats passing via nflverse (time to throw): https://github.com/nflverse/nflverse-data/releases/tag/nextgen_stats ; definitions: https://nflreadr.nflverse.com/articles/dictionary_nextgen_stats.html"],
    ["Offense's side", "The 'Off' tabs (paper Sections 1.6 and 5; code offense_response.py). Run-play blitz flag (Big Data Bowl 2020, 2017-2019): a run counts as a blitz if any off-ball defender is 1+ yard into the offensive backfield at the handoff; it partly records the play's result, so run and all-plays edges are upper bounds. Game matrix: one model per situation with blitz, pass and blitz x pass, offense-season, defense-season and situation-cell fixed effects, yards to go, clustered by game; all-plays edge weights run and pass edges by the offense's pass share; break-even = run edge that would make the all-plays edge zero; offense's gain from passing is at the defense's pass-blitz rate. Pass designs (FTN 2022-2026) are mutually exclusive: screen, then RPO pass, then play action, then standard dropback. Anticipation uses each team's rates in its earlier games that season (third game on); effects per 10 percentage points. Man/zone uses FTN 2023-2025 because Next Gen Stats coverage labels are missing on sacks and scrambles before 2023."],
    ["One definition", "The 'Def' tabs put all eleven seasons on FTN's definition. Each Next Gen Stats rusher count (2016-2021) is replaced by the share of plays with that count that FTN called a blitz on the 21,107 plays of 2022 both charted (Def - translation table); the mapping is stable by down and by half-season (Def - translation stability). Edges use that probability in place of the 0/1 blitz indicator (regression calibration), with the same controls as the paper. Def - who-rushes check counts four-man rushes with a linebacker or DB as blitzes (2022-2025). Code: harmonize_definitions.py; paper Sections 1.5, 3.7 and 3.8."],
    ["Checks", "Research-notes tables: recomputed by verify_independent.py (217 of 217 matched). Paper draft: every printed number recomputed from the raw data by factcheck_paper.py, written separately from the analysis code; results are in the 'Fact-check - paper numbers' tab. See the 'nfl blitz fact-check log' doc for how to run it yourself."],
]

VALIDATION = [
    ["Check", "Season", "Team", "Published value", "Source", "This data (regular season)", "Difference (pts)"],
]
for team, pub24, ours24, pub23, ours23 in [("DET", 37.1, 36.7, 29.9, 28.7), ("MIN", 38.8, 38.7, 50.7, 50.6), ("NYG", 32.4, 32.2, 48.8, 47.4),
                                            ("KC", 34.4, 34.8, 26.4, 26.3), ("JAX", 16.3, 16.0, 27.7, 27.9), ("GB", 18.6, 18.5, 26.0, 26.4),
                                            ("NYJ", 27.6, 27.6, 16.4, 16.4), ("ARI", 24.2, 24.6, 15.1, 14.5)]:
    VALIDATION.append(["Team blitz rate vs FTN", 2024, team, pub24 / 100, "FTN, 2024 Blitz Rates: The Blitz is Back! https://ftnfantasy.com/?p=157159", ours24 / 100, round(ours24 - pub24, 1)])
    VALIDATION.append(["Team blitz rate vs FTN", 2023, team, pub23 / 100, "FTN, 2024 Blitz Rates: The Blitz is Back! https://ftnfantasy.com/?p=157159", ours23 / 100, round(ours23 - pub23, 1)])
VALIDATION.append(["League 5+ rusher rate vs Opta", 2026, "League", 0.291, "Opta Analyst, Nov 11, 2026 https://theanalyst.com/articles/nfl-blitz-rate-minnesota-vikings-brian-flores", 0.311, 2.0])
VALIDATION.append(["QB time to throw vs ESPN (NGS)", 2023, "MIA", 2.36, "ESPN: Tagovailoa's 2.36-second time to throw was the NFL's fastest https://global.espn.com/nfl/story/_/id/39493805/four-ways-dolphins-qb-tua-tagovailoa-improve-2024", 2.36, 0.0])
VALIDATION.append(["Vikings 5+ rusher rate vs Opta", 2026, "MIN", 0.679, "Opta Analyst, Nov 11, 2026 https://theanalyst.com/articles/nfl-blitz-rate-minnesota-vikings-brian-flores", 0.723, 4.4])


def style_sheet(ws, df):
    hdr_fill = PatternFill("solid", fgColor="F3F3F3")
    for j, col in enumerate(df.columns, start=1):
        c = ws.cell(row=1, column=j)
        c.font = Font(bold=True)
        c.fill = hdr_fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
        letter = get_column_letter(j)
        is_pct = any(h in col for h in PCT_HINTS) and "EPA" not in col and "corr" not in col
        is_epa = any(h in col for h in EPA_HINTS) and not is_pct
        fmt = None
        if col.startswith("p-value"):
            fmt = "0.000"
        elif col.startswith("Time to throw"):
            fmt = "0.00"
        elif is_pct:
            fmt = "0.0%"
        elif is_epa or col in ("Shrink weight",):
            fmt = "0.000"
        if fmt:
            for i in range(2, len(df) + 2):
                ws.cell(row=i, column=j).number_format = fmt
        width = max(12, min(30, len(col) * 0.9 + 2))
        ws.column_dimensions[letter].width = width
    ws.row_dimensions[1].height = 45
    ws.freeze_panes = "A2"


def main():
    wb = Workbook()
    ws = wb.active
    ws.title = "About"
    for r in ABOUT:
        ws.append(r)
    ws["A1"].font = Font(bold=True, size=13)
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 120
    for row in ws.iter_rows(min_row=3, max_col=1):
        for c in row:
            c.font = Font(bold=True)
    ws = wb.create_sheet("Validation")
    for row in VALIDATION:
        ws.append(row)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="F3F3F3")
    for row in ws.iter_rows(min_row=2):
        if isinstance(row[3].value, float) and row[3].value < 1.5:
            row[3].number_format = "0.0%"
            row[5].number_format = "0.0%"
    for col, w in zip("ABCDEFG", [30, 8, 8, 14, 70, 22, 16]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    prepare_qb_tables()
    prepare_definition_tables()
    prepare_offense_tables()
    for name, key in SHEETS + PAPER + QB + DEFS:
        df = pd.read_csv(f"{OUT}/{key}.csv")
        if key == "presnap_features":
            pass
        if "blitz" in df.columns and key in ("coverage_behind_rush", "man_zone_by_bucket"):
            pass
        for c in ("dropbacks", "blitzes", "plays", "n", "team_seasons"):
            if c in df.columns:
                df[c] = df[c].astype("Int64")
        df = df.rename(columns=RENAME)
        df.columns = [c.replace("blitz_rate | ", "Blitz rate: ").replace("edge_shrunk | ", "Shrunk edge: ") for c in df.columns]
        ws = wb.create_sheet(name[:31])
        ws.append(list(df.columns))
        for row in df.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and pd.isna(v)) or v is pd.NA else
                       (int(v) if hasattr(v, "__int__") and type(v).__name__ in ("int64", "Int64") else v)
                       for v in row])
        style_sheet(ws, df)
    wb.save(XLSX)
    print("saved", XLSX)


if __name__ == "__main__":
    main()

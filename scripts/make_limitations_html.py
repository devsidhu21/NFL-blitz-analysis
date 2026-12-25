"""Generate 'nfl blitz limitations and known errors' (HTML for upload to Google Docs)."""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import html
import os

PAPER = os.environ.get("PAPER_URL", "https://docs.google.com/document/d/1LZSvtxGOpHUbVkTbahMnm1q_vPGiR2nhimVQnc2Q2v0/edit")
NOTES = os.environ.get("NOTES_URL", "https://docs.google.com/document/d/1zWZ2PB0PEnP6rbJKtq4c5MtKLUp2eYnovPx-A_QdU6c/edit")
SHEET = os.environ.get("SHEET_URL", "https://docs.google.com/spreadsheets/d/1G8tS3_KXZXaSWWvqE7mrCDt40_rPsVASWpGdwtXZzrw/edit")
FACTLOG = os.environ.get("FACTLOG_URL", "https://docs.google.com/document/d/1jH4eoDFdABdU6lO2iiRyeQRcYwNt4aqyPxL51bi2-wA/edit")
NOTEBOOK = os.environ.get("NOTEBOOK_URL", "https://colab.research.google.com/drive/1KwF8Qt4xJbsMmMxzMY2UDbcnTXHj76J6")
FOLDER = "https://drive.google.com/drive/folders/1zdfazSlFIFJuynVBgDBMYPQ3sct4Fwhk"
E = html.escape


def a(t, u):
    return f"<a href='{u}'>{E(t)}</a>"


def table(headers, rows):
    h = "<table border='1' cellpadding='4' style='border-collapse:collapse;font-size:9.5pt'><tr>"
    h += "".join(f"<th style='background:#f3f3f3'>{E(c)}</th>" for c in headers) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{E(c)}</td>" for c in r) + "</tr>"
    return h + "</table>"


HDR = ["Issue", "Severity", "What it affects", "How big (evidence)", "What was done", "Still open"]
H = ["<h1>nfl blitz limitations and known errors</h1>",
     f"<p><i>Every known weakness in the data, methods and conclusions of the blitz project, with how large it is, what has been done about it, and what is still open. "
     f"Written November 30, 2026; updated December 25, 2026. Companion to the {a('paper draft', PAPER)}, {a('research notes', NOTES)}, {a('data tables', SHEET)} and {a('fact-check log', FACTLOG)} "
     f"in the {a('nfl blitz analysis', FOLDER)} folder.</i></p>",
     "<p><b>Severity.</b> <b>Major</b>: could change a headline conclusion or how it should be worded. <b>Moderate</b>: changes the size or certainty of a result, not its direction. "
     "<b>Minor</b>: affects a small number of plays or a secondary table.</p>"]

H.append("<h2>The five that matter most</h2><ol>"
         "<li><b>Run plays are not charted for blitzes (partly addressed).</b> The main results describe blitzes against pass plays. A break-even test (2017-2019) shows how much worse blitzes would have to do against runs to cancel what they gain against passes, but the pass edges it starts from use the older counts (section 1). The paper now defines a run-play blitz (Section 1.6) and puts runs and passes in one game (Section 5.2), but the only run-play flag available partly records the play's result, so run estimates are upper bounds; whether blitzing costs the defense on early-down runs is still unresolved (section 4).</li>"
         "<li><b>Blitz calls are not random.</b> A positive blitz edge can mean defenses blitz too little, or that they blitz when they see something favorable before the snap. The controls rule out team, quarterback and same-game explanations, not play-by-play reads (section 3).</li>"
         "<li><b>The 2016-2021 rusher counts partly record the play's result.</b> On the 2022 plays both providers charted, the translated Next Gen Stats count makes a blitz look far better than FTN's own call does (sack effect +6.4 vs +1.6 points; the gap excludes zero). The headline now uses 2022-2026 only, charted by one provider throughout; results that need 2016-2021 may be too favorable to the blitz (section 1).</li>"
         "<li><b>The headline is a small effect with modest evidence.</b> The 2022-2026 edge is 0.021 EPA per dropback (95% CI 0.001 to 0.041, p = 0.041). Propensity weighting gives +0.018 and is not significant (p = 0.118), and no down-and-distance situation or other subgroup holds up on its own (section 3).</li>"
         "<li><b>The same author wrote the analysis and the checks.</b> The fact-check code is independent of the analysis code but not of its author's understanding of the data (section 6).</li></ol>")

# ---------------- 1. data
H.append("<h2>1. Data sources and coverage</h2>")
rows = [
    ["Blitz definition is a count (5+ rushers)", "Moderate", "Every blitz rate and edge",
     "PFF counts by who rushes (a linebacker in a four-man rush is a blitz), so its league rate runs near 33% vs 25.6% here in 2022-2026 (27.1% as charted over 2016-2026).",
     "Count definition used throughout; rush types (simulated pressure) reported separately. Who-rushes check (paper Section 3.8): on 2022-2025, counting four-man rushes with a linebacker or DB as blitzes raises the rate from 24.8% to 29.9% and the edge from +0.017 to +0.027. The conclusion does not depend on the definition.",
     "Who-rushes results exist only for 2022-2025 (FTN blitzer counts)."],
    ["2016-2021 rusher counts partly record the result", "Major", "Any result that uses 2016-2021: pooled edges, third and long, Sections 3.1-3.3, 3.5, 3.6, 4, 5.2 and 6.3",
     "Same 2022 plays, translated Next Gen Stats count vs FTN's call: effect of a blitz on sacks +6.4 vs +1.6 points (gap 4.8, 95% CI 3.6 to 5.9); success rate -3.4 vs +0.2 points (gap CI -5.8 to -1.4); 20+ yard plays +1.9 vs +0.5; EPA -0.036 vs -0.003 (gap CI -0.089 to +0.024, not significant). On plays FTN calls a standard four-man rush, the sack rate is 11.0% when Next Gen Stats counted five or more and 5.2% when it did not.",
     "Found and reported December 23, 2026 (paper Section 1.5; lead_sample.py). The headline, third-down, late-game, decision-matrix and many-comparisons results now use 2022-2026 only. The pooled edge (+0.031) is reported as support.",
     "The data cannot show which provider is right; charting a sample of the disagreements on film would. Sections that need the longer sample still use the older counts, with a caution."],
    ["Two charting eras", "Moderate", "Trends across 2021-2022",
     "2022 plays charted by both: 86.9% agreement; NGS 26.9% blitzes vs FTN 20.2%.",
     "Translated Next Gen Stats counts onto FTN's definition (paper Sections 1.5 and 3.7). Blitz rates held near 21% through 2022, so the 2021-2022 drop was a change of charting source, not of defenses. The edge in 2022-2026 (+0.021) is smaller than in 2016-2021 (+0.051), but the change is not statistically significant (p 0.15) and may partly be the provider.",
     "Whether defenses have adjusted since 2022 cannot be shown or ruled out with the data so far."],
    ["Translation assumes the 2022 mapping holds for 2016-2021", "Moderate", "2016-2021 blitz rates on one definition",
     "Each Next Gen Stats rusher count is replaced by the share FTN called a blitz in 2022 (5 rushers: 60%; 4 rushers: 3.5%). The mapping is stable within 2022, but cannot be checked before 2022, when FTN did not chart.",
     "Stability tab in the sheet.", "No overlap season exists before 2022 to test it."],
    ["Coverage labels missing on sacks and scrambles before 2023", "Moderate", "Man vs zone results (paper Section 5.5)",
     "Next Gen Stats coverage labels (2018-2022) are blank on every sack and scramble; FTN's 2023-2025 labels cover nearly every dropback. Using 2018-2025 made blitz edges within man and zone look like zero because most sacks dropped out.",
     "Man vs zone uses 2023-2025 only.", "Three seasons; design-by-coverage cells for screens and RPO passes are too small to read."],
    ["Anticipation measured from earlier-game tendencies", "Moderate", "Whether offenses and defenses respond to each other (paper Section 5.4)",
     "Each team's earlier-game rates stand in for what the opponent expects; scouting and game plans are not observed.", "Uses only information available before kickoff (third game on).",
     "Effects are small (under 1 point per 10 points of tendency) and could reflect other team traits."],
    ["Situation-level estimates are imprecise", "Major", "Any advice about when to blitz",
     "On 2022-2026 no down-and-distance situation is significant. Same offense, same game: 1st down +0.017 (p 0.223), 3rd & 10+ +0.066 (p 0.124), 3rd & 5-9 -0.002 (p 0.960).",
     "Earlier drafts' claims of significant edges on first down and third and long are withdrawn; they relied on 2016-2021.", "More seasons of FTN charting are needed to tell where blitzing pays."],
    ["Blitzes charted only on dropbacks", "Major", "All early-down conclusions; any all-plays claim",
     "FTN records 0 rushers and 0 blitzers on essentially every designed run (all 13,714 in 2025); NGS leaves the count blank on over 99% of runs.",
     "Break-even test; Big Data Bowl 2020 handoff flag (paper Rule 1, Sections 1.6 and 5.2), reported as an upper bound.", "No clean measure of blitzes on runs until Rule 1 is checked on film or full tracking is available."],
    ["Sack plays missing labels before 2023", "Moderate", "Pressure rates, coverage tables, time to throw (2016-2022)",
     "NGS participation leaves pressure, coverage and time to throw blank on sacks.",
     "Sacks counted as pressures (FTN marks all 4,178 sacks in 2023-2025 as pressures); coverage tables use 2023-2025 only; time to throw excludes sacks.", "Coverage results rest on three seasons."],
    ["Partial 2026 season", "Minor", "2026 rows; anything pooled through 2026",
     "Data runs through November 26, 2026 (Weeks 1-11 plus four Week 12 games). No 2026 participation data, so personnel, formation, pressure and coverage end in 2025.",
     "Date range stated precisely; fact-check filters 2026 to the same games.", "2026 numbers will move as games and charting corrections arrive."],
    ["Charting error in the sources", "Moderate", "All blitz counts",
     "FTN is charted by hand, NGS from tracking; our counts match FTN's published 2024 team rates within 0.4 points and 2023 within 1.4.",
     "Validation tab in the sheet.", "No play-level audit of FTN against film."],
    ["Simulated pressure exists only in FTN", "Minor", "Rush-type tables",
     "Requires FTN's blitzer count (2022-2025); plays with a missing blitzer count are a separate category.", "Rush-type tables limited to 2022-2025.", "No pre-2022 rush types."],
    ["Personnel and formation coding", "Minor", "Personnel and formation tables",
     "Fullbacks counted as backs (a collaborator's version that missed this got different two-back results). Formation comes from NGS labels before 2022 and FTN quarterback location after; empty backfield is coded differently in each.",
     "Coding documented; independent re-check matches. Receivers are now counted from the players listed; before December 25, 2026 they were inferred from backs and tight ends, which put plays with a sixth lineman in too light a class.", "Era differences in formation coding not quantified."],
    ["Play-by-play can be revised", "Minor", "EPA-based numbers",
     "nflverse rebuilds play-by-play when its EPA model changes.", "Fact-check notebook notes that EPA numbers could move slightly; counts and rates should not.", "Pin a data snapshot for the final version."],
]
H.append(table(HDR, rows))

# ---------------- 2. outcomes
H.append("<h2>2. How outcomes are measured</h2>")
rows = [
    ["EPA is a model", "Moderate", "Every edge in EPA",
     "Expected points come from the nflverse model; they do not adjust for opponent strength and value sacks and incompletions by field position.",
     "Success rate, first-down rate, sacks and explosives reported alongside.", "No check with an alternative expected-points model."],
    ["Average EPA ignores risk", "Moderate", "Late-game and close-score advice",
     "A blitz widens outcomes (2016-2025: sacks 5.6% to 8.1%, 20+ yard plays 7.8% to 9.4%; on FTN's 2022-2025 calls alone, sacks 6.1% to 7.9%); average EPA treats a gamble and a sure thing alike.",
     "Trade-off table in the paper; win probability as the payoff for 4th-quarter dropbacks within 8 points, 2022-2026 (paper 6.4): blitz edge +0.08 win-probability points per dropback overall (p 0.631), +0.36 when the defense trails (p 0.072).",
     "No row is significant and the trailing-vs-leading gap is not either (p 0.565); two-minute situations not split out."],
    ["Success rate and EPA can disagree", "Moderate", "Third-and-long conclusions",
     "On 3rd & 10+ in 2022-2026, with the same offense in the same game, a blitz changes the conversion rate by -0.4 points (p 0.738) while sacks rise 4.5 points; on no third-down distance does it lower conversions significantly.",
     "Paper 6.1 reports EPA, conversion, sacks and big plays side by side for each third-down distance.", "Any third-and-long gain is in the quality of the stop, not in getting off the field; whether staffs should value it depends on the payoff they use."],
]
H.append(table(HDR, rows))

# ---------------- 3. inference
H.append("<h2>3. Cause and effect, and statistics</h2>")
rows = [
    ["Defenses choose when to blitz", "Major", "Interpreting the edge as 'blitz more'",
     "Defenses blitz mobile quarterbacks who extend plays 4.1 points more than quick-release pocket passers in the same situation, so selection exists.",
     "Controls for situation cells, offense- and defense-season, quarterback-season, and same offense in the same game: the 2022-2026 edge stays between +0.021 and +0.022.",
     "Propensity weighting on pre-snap information (paper 4.7) gives +0.018 on 2022-2025 (p 0.118) and +0.029 on 2016-2025. Selection on what the defense sees before each snap and is not in the data (protection, alignment, a tell) cannot be removed."],
    ["A positive edge does not mean more blitzing would keep paying", "Major", "Policy advice",
     "In equilibrium the offense adjusts: more blitzing invites more blitz-beaters.", "Paper frames results as near-equilibrium with a small gap.",
     "Out-of-sample test (paper 6.3): the one cell picked on 2016-2023 (1st down, within 8) kept an edge of +0.027 in 2024-2026 (CI -0.015 to +0.070), about half its training size, as blitz rates rose. Three test seasons cannot separate shrinkage from noise or from the change of provider."],
    ["The offense's play is not fixed", "Moderate", "Break-even test; run/pass comparisons",
     "Quarterbacks change plays at the line after seeing the defense, so play type partly depends on the defense's look.", "Assumption stated.", "Size unknown."],
    ["Many comparisons", "Moderate", "Situation-by-look cells",
     "Dozens of cells; about 1 in 20 will look significant at 5% by chance.", "Main hypotheses stated in the theory section; shrinkage for team cells.",
     "Benjamini-Hochberg and Holm corrections over the 29 subgroup tests (paper 6.5): 4 have p < 0.05 and none passes a 10% false discovery rate or Holm. Subgroup results are reported as suggestive."],
    ["Decision matrix leans are not established", "Major", "Section 7 of the paper and the interactive call sheet",
     "None of the 35 situation-by-archetype cells passes a 10% false discovery rate, and quarterback types do not differ beyond noise; the second-and-1-6 lean sits barely above the line, and first down is a mix only because of the drive check; the +/-0.02 EPA lean threshold is a judgment call; formation and score filters add no detectable signal beyond noise.",
     "Thin cells are shrunk toward their situation (empirical Bayes); uncertain cells are marked; every cell shows its own estimate and interval.", "Re-estimate as 2026-2027 data arrive; a coordinator-specific version would need team-level data that is too noisy today."],
    ["Drive results do not back up the edge in expected points", "Major", "The headline edge, the first-down lean, Sections 7 to 9",
     "From the same situation and yard line, drives with a blitz ended in touchdowns 0.9 points more often (p = 0.017) and 1.4 points more often on first down (p = 0.017). Net points on the drive lean the same way but are not significant (+0.035, p = 0.142).",
     "Reported in Section 8.4, the abstract and the conclusion; first down moved from blitz to mix on the call sheet.", "Whether blitzes cause this or defenses blitz on drives that are already going badly cannot be separated with these data."],
    ["Section 8 is exploratory", "Moderate", "Blitz splits, simulated pressure, opponents (paper Section 8)",
     "The analyses were chosen after the main results were known. Five defenses ran 25% of simulated pressures; without them the EPA gain is -0.028 (p = 0.282). It was near zero in 2023. FTN marks 5.1% of dropbacks as simulated pressures; another source reports 14% to 20% of early-down plays.",
     "Labeled exploratory in the paper; cautions listed in 8.3.", "Film check of simulated pressures; FTN's 2026 file does not mark blitzers on four-man rushes, so 2026 cannot test it."],
    ["Team-level results are noisy", "Moderate", "Team tables and any team-specific claim",
     "Single-season team edges have standard errors of 0.09-0.15 EPA; shrinking toward the league value pulls them all the way back in 44 of 77 cells.",
     "Shrinkage reported; team claims avoided.", "Pooling by defensive coordinator not done."],
    ["Dropbacks include scrambles, sacks and penalty plays", "Minor", "Sample definition",
     "These are part of the pass-play payoff, but definitions differ from some published rates.", "Stated in the sheet's About tab.", "None."],
]
H.append(table(HDR, rows))

# ---------------- 4. runs
H.append("<h2>4. The run-play gap in detail</h2>")
H.append("<p>Everything tried so far to measure blitzes against the run, and what each can and cannot show.</p>")
rows = [
    ["Break-even test", "Moderate", "Whether conclusions hold over all plays",
     "In 2017-2019 (paper 5.2), blitzes would have to cost the defense more than 0.056 EPA per run to cancel the all-situations edge, 0.597 on 3rd & 10+ and 1.318 on 3rd & 5-9 (implausible), but only 0.014 on 1st down (plausible).",
     "Reported in paper 5.2 as a bound. The pass edges it starts from use Next Gen Stats' 2017-2019 counts, which partly record the result (section 1), so the break-even figures may be too generous to the blitz.", "Assumes the blitz rate is the same on runs and passes."],
    ["Big Data Bowl 2024 and 2025 tracking (full plays)", "Major", "A direct run-blitz measure (paper Rule 2)",
     "Both Kaggle downloads now return only a note that the dataset was removed at the host's request (2025 checked November 30, 2024 checked December 2, 2026).",
     "Detection notebook built and tested on simulated data; its approach informed by exploratory checks on one public game; an access-request email to the NFL drafted.", "No data unless the NFL grants access."],
    ["Big Data Bowl 2020 (one frame at the handoff, 31,007 runs, 2017-2019)", "Major", "Run-blitz rate and payoff",
     "Flag (paper Rule 1): an off-ball defender at least 1 yard into the backfield at the handoff. Flags 19.7% of runs (all downs) vs a 28.3% pass-blitz rate on dropbacks in the same games. Run-flag and pass-blitz rates correlate 0.35 across 96 defense-seasons, and game to game within a defense's season the run flag rises 0.17 points per point of pass-blitz rate (p <0.001), so it partly captures the call. It fires on 26.1% of runs that gained no yards vs 18.3% of runs that gained 4+, so it partly records the result. (Earlier notes quoted 19.5% of early-down runs and a 0.39 team correlation on early downs only.)",
     "Paper Section 1.6 sets it out as Rule 1 and Section 5.2 uses it only as an upper bound.",
     "The flag partly records the play's result (an unblocked defender in the backfield), so outcome comparisons overstate the value of blitzing."],
    ["What the 2020 data says about outcomes (upper bound)", "Major", "Whether blitzing pays against the run",
     "Flagged runs: success 36.3% vs 39.4%; with controls 2.0 points lower success (p 0.006) and 0.031 lower EPA (p 0.013); on 1st down +0.019 EPA, not significant. Flagged early-down runs were stuffed more often (26.1% vs 17.9%) but also went for 10+ yards more often (12.6% vs 10.3%) and 20+ more often (3.5% vs 2.3%).",
     "Treated as the most blitzing could plausibly be worth on runs, because both kinds of flag error favor the blitz.",
     "Cannot rule out that blitzing costs the defense on early-down runs, which is what the first-down conclusion needs."],
    ["Film check of Rule 1 (not yet done)", "Major", "Whether the run flag can be trusted",
     "Not started. Protocol in paper Section 5.7: chart a random sample of 300-500 early-down runs from All-22 film (were five or more defenders sent at the snap?) and measure agreement with the flag.",
     "Needs All-22 access and charting time (Devin).", "Until done, run-play results stay upper bounds."],
    ["Blitz tendency as a stand-in (public data)", "Major", "An alternative without tracking",
     "A defense's situational blitz rate on passes predicts only a third of its actual calls and implies a pass-play effect of 0.35 EPA vs 0.016 measured directly.",
     "Rejected: fails its own validation.", "None."],
    ["Movement after the snap is a reaction", "Major", "Any tracking-based run-blitz rule",
     "On the one public full-tracking game (KC at NE, 2017), linebackers on runs moved toward the line within 0.3 s as fast as blitzers.",
     "Detection notebook uses only alignment, pre-snap movement and the first 0.1 s.", "Pre-snap signals separated blitzes only moderately in that game (10 blitzes)."],
]
H.append(table(HDR, rows))

# ---------------- 5. specific analyses
H.append("<h2>5. Specific analyses</h2>")
rows = [
    ["Quarterback archetype cut-offs", "Moderate", "Section 4 of the paper",
     "Mobile = top 30% of mobility; quick release = below the median time to throw (2.78 s); 150+ dropbacks. With fixed cut-offs, 32.9% of labels changed between back-to-back seasons, mostly for quarterbacks near a line.",
     "A buffer (within 1.5 points of mobility or 0.05 s of the median, a quarterback keeps last season's side, but switches after a second straight season on the other side) cuts that to 21.2% and holds 40 labels, none for more than one season. A version without the two-season switch cut flips to 18.5% but kept 14 labels against the quarterback's own numbers for two or more straight seasons. Section 4.6 adds continuous mobility and time-to-throw models, which need no cut-offs: neither changes the edge significantly. Labels spot-checked against well-known quarterbacks.",
     "Group edges still move with the labels of quarterbacks near the lines; the continuous models are the firmer test."],
    ["Time to throw is affected by blitzing", "Moderate", "Archetype labels",
     "A quarterback blitzed often throws faster, which can move him toward 'quick release'.", "Previous-season labels reported alongside.", "None."],
    ["Small archetype group", "Minor", "Mobile, quick-release results", "33 quarterback-seasons.", "Flagged in the paper.", "None."],
    ["Quarterback sneaks counted as designed runs", "Minor", "Mobility measure",
     "Play-by-play has no sneak flag; sneak-heavy quarterbacks look slightly more mobile.", "Stated in the paper.", "Could exclude short-yardage quarterback runs."],
    ["Season definitions differ", "Minor", "Archetype inputs",
     "Mobility uses regular season and playoffs; Next Gen Stats time to throw is regular season only; 2026 uses Weeks 1-11.", "Stated in the paper.", "None."],
    ["Joint model is linear with few interactions", "Moderate", "Section 3.5 of the paper",
     "Formation, personnel and package effects are added, not combined; heavy personnel's change (-0.057) is not significant (p 0.118).", "Reported with standard errors.", "No richer model tested."],
    ["Equilibrium test is cross-team only", "Moderate", "Equilibrium section of the notes",
     "Correlation between team blitz rate and blitz edge (+0.18 on 3rd & 10+) is a weak test.", "Reported as weak; paper 6.2 adds serial-correlation and predictability tests: calls streak within games (well beyond a shuffled placebo) and are moderately predictable (AUC 0.666), but predictable blitzes paid no less.",
     "Predictability is measured with public pre-snap information only; what offenses actually read at the line is not in the data."],
]
H.append(table(HDR, rows))

# ---------------- 6. verification
H.append("<h2>6. How far the checking goes</h2>")
rows = [
    ["Same author for analysis and checks", "Major", "Confidence in every number",
     f"The {a('fact-check notebook', NOTEBOOK)} recomputes all 1,455 paper numbers and 52 quarterback labels with separate code (1,507 of 1,507 match); verify_independent.py checks 217 research-notes values (217 match). Both were written by Claude.",
     "Code paths kept separate; outside comparisons with FTN, Opta and ESPN.", "An outside person rebuilding two headline numbers (25.6% blitz rate, +0.021 edge, 2022-2026) with their own code."],
    ["Outside sources partly checked from search text", "Minor", "Published-statistics citations",
     "Some background sources were read from search-result text rather than opened; one (Burke 2008) could not be opened. Every source cited in the paper draft has now been opened (the last five on December 19, 2026).", "Status of each source in the fact-check log.", "Open the remaining 'Indexed' background sources (not cited in the paper) if they are used."],
    ["Simulated-data testing", "Moderate", "Run-blitz detection notebook",
     "Tested end to end on simulated data built to the dataset's format; real data will be noisier.", "Built-in checks (pass-play accuracy, play action, run vs pass rates, validation of the payoff estimate on passes).", "Not run on real full-play data."],
]
H.append(table(HDR, rows).replace("&lt;a href=&#x27;", "<a href='").replace("&#x27;&gt;", "'>").replace("&lt;/a&gt;", "</a>"))

# ---------------- 7. errors found
H.append("<h2>7. Errors found and fixed so far</h2><ul>"
         "<li>Five prose claims in the first research notes were wrong or overstated, plus corrections to published-source details (16 items in all); each is listed in the fact-check log.</li>"
         "<li>2022 pressure rates excluded sacks because the NGS file leaves pressure blank on sacks; fixed by counting sacks as pressures.</li>"
         "<li>Coverage tables included 2022, where coverage is blank on sacks; restricted to 2023-2025.</li>"
         "<li>A cross-team correlation was reported as +0.19; the correct value is +0.18. The wrong copy was replaced.</li>"
         "<li>Several citations had wrong titles or authors (Bundrick, Jordan-Melouk-Perry, Michels-Bajons-Fischer, Seth); corrected.</li>"
         "<li>The docs said data ran 'through Week 12 of 2026'; it runs through November 26 (one Week 12 game was not yet charted). Wording fixed; no numbers changed.</li>"
         "<li>The paper said time to throw excluded sacks, but 2-3% of 2023-2025 sacks were included; now excluded explicitly, printed values unchanged.</li>"
         "<li>A collaborator's analysis miscounted fullbacks in personnel and mislabeled its 2025 season as partial; documented in the collaboration notes.</li></ul>")

# ---------------- 8. data use
H.append("<h2>8. Data use and attribution</h2><ul>"
         "<li>nflverse play-by-play, participation, FTN charting and Next Gen Stats data carry their own license and attribution terms (linked in the paper's sources); credit FTN and nflverse in anything published.</li>"
         "<li>Big Data Bowl 2020 data was downloaded under that Kaggle competition's rules; check those rules on data use before publishing results that rely on it.</li>"
         "<li>Big Data Bowl 2025 data has been withdrawn by the NFL. Copies re-uploaded by other users should not be used for work shared with NFL teams.</li></ul>")

# ---------------- 9. priorities
H.append("<h2>9. What would close the biggest gaps</h2><ol>"
         "<li>Chart the blind film sample of 2017-2019 early-down runs (the run blitz film charting sheet) to check Rule 1, and chart a sample of the 2022 passes where Next Gen Stats and FTN disagree to see which count is right.</li>"
         "<li>Re-run the out-of-sample check when 2026 is complete and again after 2027, so the test period is long enough to tell shrinkage from noise.</li>"
         "<li>Have someone outside the project rebuild the two headline numbers from the raw files.</li></ol>")

open(f"{_OUT}/limitations.html", "w").write("<html><head><meta charset='utf-8'></head><body style='font-family:Arial;font-size:11pt'>" + "\n".join(H) + "</body></html>")
print("ok")

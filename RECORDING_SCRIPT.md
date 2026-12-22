# 5-minute recording plan

Open the notebook in Jupyter with outputs already showing. Re-run cells live if you like; it takes about 2 seconds.

**0:00-0:30 The problem.** "Keyword filters reward people who paste buzzwords and miss people who use different
words. I built a screener that explains every score and checks its own fairness." Show `data/job_spec.json`.

**0:30-1:15 Redaction (section 1).** Show Tom's CV with name, contact and date of birth removed. "The scorer never
sees these, so they can't affect the result."

**1:15-2:15 Shortlist and explanations (sections 2-3).** Scroll the ranked table. Read Daniel's explanation: his
"statistical forecasting" counts as demand forecasting. Then Tom: everything is "listed only under SKILLS", so he
gets partial credit and a flag to check in interview.

**2:15-2:45 LLM step (section 4).** "With an API key, Claude writes a recruiter summary and interview questions from
the redacted CV. It can't change the score; the score stays explainable."

**2:45-4:15 How I checked it (section 5).** The chart: the keyword filter puts Tom first and Daniel ninth; the tool
lines up with the recruiter ratings (0.93 vs 0.55). Then the fairness table: changing name, age, date of birth or
city moves no score. Mention the 6 tests (`pytest -q`, optional to run on screen).

**4:15-5:00 Limits and next steps.** Synonym list needs maintaining, TF-IDF is word overlap not meaning, 12 CVs is a
demo. Next: more data, several raters, outcome checks by group. The same approach (explainable scores, a baseline
to beat, a held-out check) is how I'd approach forecast models in demand planning.

# CV screening assistant

Scores CVs against a job spec, explains every score with a quote from the CV, and flags what to check in an interview.
Personal details are removed before scoring. The tool recommends; a recruiter decides.

All CVs, ratings and the job spec are made up.

## Run it

```bash
pip install -r requirements.txt
python screener.py                     # ranked shortlist with explanations in the terminal
jupyter notebook screening_demo.ipynb  # demo + evaluation
pytest -q                              # 6 tests
```

Optional: set `ANTHROPIC_API_KEY` to have Claude write a short recruiter summary and two interview questions per
candidate. Only the redacted CV is sent, and the LLM cannot change the score.

## How the score works (0-100)

| Part | Weight | What it measures |
|---|---|---|
| Must-have skills | 50% | Demand forecasting, SQL, Excel. Full credit if shown in work experience, 40% if only listed under SKILLS, partial for related experience (e.g. revenue forecasting) |
| Nice-to-have skills | 20% | Python, S&OP, SAP, BI tools, statistics, ML, stakeholder and inventory management |
| Experience | 15% | Years from role date ranges, overlaps merged, compared with the minimum |
| Text similarity | 15% | TF-IDF cosine similarity between the job description and the CV's summary and experience |

Recommendation: **Advance** (70+, no missing must-haves, meets minimum years), **Review** (45+), otherwise **Not now**.

## Results on the sample data

| | Spearman vs recruiter ratings | Strong candidates in top 4 |
|---|---|---|
| This tool | 0.93 | 4 of 4 |
| Keyword filter | 0.55 | 2 of 4 |

Changing a candidate's name, contact details, city, or adding an age or date of birth changes no score (largest change: 0.0).

![Tool vs keyword filter](tool_vs_keyword.png)

## Limits

- Synonyms only work if they are in the `SKILLS` list in `screener.py`.
- TF-IDF measures shared words, not meaning.
- 12 CVs is a demo. Real use needs many more CVs, ratings from several recruiters, and checks of outcomes by group.

## Files

```
screener.py                 the tool
screening_demo.ipynb        demo and evaluation (already run, open it to see results)
test_screener.py            unit tests
job_spec.json               job spec (must-have, nice-to-have, min years, description)
01_...txt to 12_...txt      12 fictional CVs
recruiter_labels.csv        sample 1-5 ratings used for evaluation
shortlist.csv               the tool's output
tool_vs_keyword.png         comparison chart
```

The code also works if you put the CVs in `data/cvs/`, data files in `data/` and the code in `src/`.

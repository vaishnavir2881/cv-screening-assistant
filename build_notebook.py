"""Builds screening_demo.ipynb. Run: python build_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("""# CV screening assistant: demo and evaluation

**Problem:** Recruiters screening for analytical roles read dozens of CVs per opening. Keyword filters are fast but
reward people who paste every buzzword into a skills list, and miss people who describe the same skill in different words.

**What this does:** Scores each CV against a job spec, explains every point with a quote from the CV, and flags what
to check in an interview. Personal details are redacted before scoring. The tool recommends; the recruiter decides.

All CVs and the job spec are made up."""),
    code("""import sys, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.path[:0] = ["src", "."]  # works with or without the src folder
from screener import load_job, load_cvs, screen, keyword_baseline, redact, llm_summary, data_path, output_path

job = load_job()
cvs = load_cvs()
print(job["title"], "|", len(cvs), "CVs")
print("Must-have:", job["must_have"])"""),
    md("## 1. Redaction: what the scorer actually sees"),
    code("""print(redact(cvs["04_tom_becker.txt"]))"""),
    md("## 2. Ranked shortlist"),
    code("""results = screen(cvs, job)
table = pd.DataFrame([{
    "CV": r.cv_file, "Score": r.score, "Recommendation": r.recommendation,
    "Years": r.years_experience, "Flags": "; ".join(r.flags)} for r in results])
table"""),
    md("## 3. Every score comes with its reasons"),
    code("""by_file = {r.cv_file: r for r in results}
print(by_file["02_daniel_okafor.txt"].explanation())
print()
print(by_file["04_tom_becker.txt"].explanation())"""),
    md("""## 4. Optional: LLM summary for the recruiter
With an `ANTHROPIC_API_KEY` set, Claude writes a short summary and interview questions from the **redacted** CV.
Without a key, a template summary is used. The LLM never changes the score."""),
    code("""print(llm_summary(by_file["08_lucas_moreau.txt"], cvs["08_lucas_moreau.txt"], job))"""),
    md("""## 5. How I checked the results

**5a. Agreement with recruiter ratings.** `recruiter_labels.csv` holds a 1-5 rating per CV, the way a
recruiter would judge it (sample ratings, made up like the CVs). I compare the tool and a plain keyword filter
against those ratings. Because the same person wrote the CVs and the ratings, treat the numbers as a sanity
check, not proof."""),
    code("""labels = pd.read_csv(data_path("recruiter_labels.csv"))
base = keyword_baseline(cvs, job)
labels["tool_score"] = labels.cv_file.map({r.cv_file: r.score for r in results})
labels["keyword_score"] = labels.cv_file.map(base)

def top_k_hits(col, k=4):
    top = set(labels.nlargest(k, col).cv_file)
    good = set(labels[labels.recruiter_score >= 4].cv_file)
    return len(top & good)

summary = pd.DataFrame({
    "Spearman vs recruiter": [spearmanr(labels.tool_score, labels.recruiter_score)[0],
                              spearmanr(labels.keyword_score, labels.recruiter_score)[0]],
    "Strong candidates in top 4 (of 4)": [top_k_hits("tool_score"), top_k_hits("keyword_score")],
}, index=["This tool", "Keyword filter"]).round(2)
summary"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, col, title in [(axes[0], "keyword_score", "Keyword filter"), (axes[1], "tool_score", "This tool")]:
    # spread candidates with the same rating sideways so labels don't overlap
    x = labels.recruiter_score.astype(float).copy()
    for rating, grp in labels.groupby("recruiter_score"):
        order = grp[col].rank(method="first") - 1
        x[grp.index] = rating + (order - (len(grp) - 1) / 2) * 0.28
    ax.scatter(x, labels[col], s=60, color="#3b6ea5")
    for i, row in labels.iterrows():
        ax.annotate(row.cv_file[3:].split("_")[0].title(), (x[i], row[col]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    rho = spearmanr(labels[col], labels.recruiter_score)[0]
    ax.set_title(f"{title} (Spearman {rho:.2f})")
    ax.set_xlabel("Recruiter rating (1-5)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Score (0-100)")
plt.tight_layout(); plt.savefig(output_path("tool_vs_keyword.png"), dpi=150); plt.show()"""),
    md("""**5b. Fairness check (counterfactual test).** I change only personal details (name, contact, city,
an added age and date of birth) and re-score. A fair scorer should give the same score every time."""),
    code("""import re
variants = {
    "different name": lambda t: re.sub(r"^.*", "Alex Smith", t, count=1),
    "added age 58": lambda t: t.replace("\\nSUMMARY", "\\nAge: 58\\nSUMMARY", 1),
    "added date of birth": lambda t: t.replace("\\nSUMMARY", "\\nDate of birth: 01/01/1968\\nSUMMARY", 1),
    "different contact/city": lambda t: re.sub(r"\\n.*@.*\\n", "\\nx@example.org | +1 555 0000 | Lagos\\n", t, count=1),
}
original = {r.cv_file: r.score for r in results}
rows = []
for label, change in variants.items():
    changed = {r.cv_file: r.score for r in screen({k: change(v) for k, v in cvs.items()}, job)}
    rows.append({"Change": label, "Largest score change": max(abs(changed[k] - original[k]) for k in cvs)})
pd.DataFrame(rows)"""),
    md("""**5c. Spot checks.** I read every explanation above against its CV. Known limits:
- Synonyms only work if they are in the skill list (`SKILLS` in `src/screener.py`); new wording needs adding.
- Similarity uses TF-IDF, so it measures shared words, not meaning.
- 12 CVs is a demo, not a validation. Real use would need many more CVs, ratings from several recruiters and a check of outcomes by group."""),
    code("""table.to_csv(output_path("shortlist.csv"), index=False)
print("Saved shortlist.csv and tool_vs_keyword.png")"""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "screening_demo.ipynb")
print("wrote screening_demo.ipynb")

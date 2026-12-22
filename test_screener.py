import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))  # folder layout
sys.path.insert(0, str(HERE))                 # all files in one folder

from screener import load_cvs, load_job, redact, screen, split_sections, match_skill, years_of_experience  # noqa: E402

JOB = load_job()
CVS = load_cvs()


def test_redaction_removes_personal_details():
    text = redact(CVS["04_tom_becker.txt"])
    assert "Tom Becker" not in text
    assert "@" not in text
    assert "Date of birth" not in text


def test_synonym_counts_as_demand_forecasting():
    sections = split_sections(redact(CVS["02_daniel_okafor.txt"]))
    assert match_skill("demand forecasting", sections).status == "experience"


def test_skills_list_only_gets_partial_credit():
    sections = split_sections(redact(CVS["04_tom_becker.txt"]))
    m = match_skill("sql", sections)
    assert m.status == "skills_only" and m.credit < 1


def test_overlapping_roles_not_double_counted():
    exp = "A — X | 2020 – 2022\nB — X | 2021 – 2022"
    assert years_of_experience(exp) == 2.5


def test_below_minimum_experience_is_not_advanced():
    r = {r.cv_file: r for r in screen(CVS, JOB)}["05_sara_levi.txt"]
    assert r.recommendation != "Advance"


def test_personal_details_do_not_change_scores():
    base = {r.cv_file: r.score for r in screen(CVS, JOB)}
    renamed = {k: "Alex Smith\n" + v.split("\n", 1)[1] for k, v in CVS.items()}
    assert {r.cv_file: r.score for r in screen(renamed, JOB)} == base

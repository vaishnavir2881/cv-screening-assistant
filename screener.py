"""CV screening assistant.

Scores CVs against a job spec and explains every score.

Pipeline:
  1. Redact personal details (name, contact, age, date of birth) so they can't affect the score.
  2. Split the CV into sections and find skills with a synonym list. A skill shown in
     work experience counts fully; one only listed under SKILLS counts partly.
  3. Work out years of experience from the date ranges of each role.
  4. Compare the CV text with the job description (TF-IDF cosine similarity).
  5. Combine everything into a 0-100 score, flags and a recommendation.
  6. Optional: ask an LLM (Claude) for a short summary and interview questions.
     The LLM never changes the score.

The tool recommends; a recruiter decides.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TODAY = 2026 + 11 / 12  # December 2026, used for "Present"

# ---------------------------------------------------------------------------
# Skill synonyms. Each skill has full-credit patterns and optional "related"
# patterns that earn partial credit (for example finance forecasting is close to
# demand forecasting, but not the same).
# ---------------------------------------------------------------------------
SKILLS: dict[str, dict] = {
    "demand forecasting": {
        "patterns": [r"demand forecast\w*", r"statistical forecast\w*", r"time[- ]series forecast\w*",
                     r"sales forecast\w*", r"forecast accuracy", r"\bmape\b"],
        "related": [(r"revenue forecast\w*|budget\w* forecast\w*|forecast\w*", 0.5)],
    },
    "sql": {"patterns": [r"\bsql\b", r"postgresql", r"mysql", r"t-sql"], "related": [(r"snowflake", 0.7)]},
    "excel": {"patterns": [r"\bexcel\b", r"spreadsheet"]},
    "python": {"patterns": [r"\bpython\b"]},
    "s&op": {"patterns": [r"s&op", r"sales and operations planning"]},
    "sap": {"patterns": [r"\bsap\b"]},
    "power bi": {"patterns": [r"power ?bi"]},
    "tableau": {"patterns": [r"\btableau\b"]},
    "statistics": {"patterns": [r"\bstatistic\w*", r"exponential smoothing", r"regression", r"seasonal decomposition"]},
    "machine learning": {"patterns": [r"machine learning", r"gradient boosting", r"\bml\b"]},
    "stakeholder management": {"patterns": [r"stakeholder", r"cross-team alignment", r"consensus meeting"]},
    "inventory management": {"patterns": [r"inventory", r"replenishment", r"safety stock"]},
}

EVIDENCE_WEIGHT = {"experience": 1.0, "skills_only": 0.4, "missing": 0.0}

WEIGHTS = {"must_have": 0.50, "nice_to_have": 0.20, "experience": 0.15, "similarity": 0.15}
THRESHOLDS = {"advance": 70, "review": 45}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class SkillMatch:
    skill: str
    status: str          # "experience", "skills_only", "related" or "missing"
    credit: float        # 0..1
    evidence: str = ""   # the line that matched


@dataclass
class Result:
    cv_file: str
    score: float
    recommendation: str
    years_experience: float
    similarity: float
    must_have: list[SkillMatch]
    nice_to_have: list[SkillMatch]
    flags: list[str] = field(default_factory=list)
    components: dict = field(default_factory=dict)

    def explanation(self) -> str:
        lines = [f"{self.cv_file}: {self.score:.0f}/100 -> {self.recommendation}",
                 f"  Experience: {self.years_experience:.1f} years | Text similarity to job: {self.similarity:.2f}"]
        for label, group in (("Must-have", self.must_have), ("Nice-to-have", self.nice_to_have)):
            found = [m for m in group if m.credit > 0]
            missing = [m.skill for m in group if m.credit == 0]
            for m in found:
                where = {"experience": "shown in experience", "skills_only": "listed only under SKILLS",
                         "related": "related experience only"}[m.status]
                lines.append(f"  {label} ✓ {m.skill} ({where}) — \"{m.evidence[:80]}\"")
            if missing:
                lines.append(f"  {label} ✗ missing: {', '.join(missing)}")
        for f in self.flags:
            lines.append(f"  ⚠ {f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 1: redaction
# ---------------------------------------------------------------------------
REDACT_LINE = re.compile(r"(@|\+\d|date of birth|\bdob\b|\bage\s*:|linkedin\.com)", re.I)


def redact(cv_text: str) -> str:
    """Drop the name line, contact lines, age and date of birth. Remove years from EDUCATION."""
    lines = cv_text.strip().splitlines()
    kept = []
    for i, line in enumerate(lines):
        if i == 0:                      # first line is the candidate's name
            kept.append("[CANDIDATE]")
            continue
        if REDACT_LINE.search(line):
            continue
        kept.append(line)
    text = "\n".join(kept)
    # graduation years can reveal age
    edu = re.search(r"EDUCATION\n(.*)", text, re.S)
    if edu:
        text = text[: edu.start(1)] + re.sub(r",?\s*\b(19|20)\d{2}\b", "", edu.group(1))
    return text


# ---------------------------------------------------------------------------
# Step 2: sections and skills
# ---------------------------------------------------------------------------
SECTION_RE = re.compile(r"^(SUMMARY|EXPERIENCE|SKILLS|EDUCATION)\s*$", re.M)


def split_sections(text: str) -> dict[str, str]:
    parts = SECTION_RE.split(text)
    sections = {"HEADER": parts[0]}
    for name, body in zip(parts[1::2], parts[2::2]):
        sections[name] = body.strip()
    return sections


def _find(patterns: list[str], text: str) -> str:
    for line in text.splitlines():
        for p in patterns:
            if re.search(p, line, re.I):
                return line.strip(" -")
    return ""


def match_skill(skill: str, sections: dict[str, str]) -> SkillMatch:
    spec = SKILLS[skill]
    work_text = sections.get("SUMMARY", "") + "\n" + sections.get("EXPERIENCE", "")
    hit = _find(spec["patterns"], work_text)
    if hit:
        return SkillMatch(skill, "experience", EVIDENCE_WEIGHT["experience"], hit)
    for pattern, credit in spec.get("related", []):
        hit = _find([pattern], work_text)
        if hit:
            return SkillMatch(skill, "related", credit, hit)
    hit = _find(spec["patterns"], sections.get("SKILLS", ""))
    if hit:
        return SkillMatch(skill, "skills_only", EVIDENCE_WEIGHT["skills_only"], hit)
    return SkillMatch(skill, "missing", 0.0)


# ---------------------------------------------------------------------------
# Step 3: years of experience
# ---------------------------------------------------------------------------
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
RANGE_RE = re.compile(
    r"\|\s*(?:(\w{3})\w*\s+)?(\d{4})\s*[–-]\s*(?:(?:(\w{3})\w*\s+)?(\d{4})|(present|current))", re.I)


def _to_year(month: str | None, year: str, is_end: bool) -> float:
    if month and month.lower()[:3] in MONTHS:
        return int(year) + MONTHS[month.lower()[:3]] / 12
    return int(year) + (0.5 if is_end else 0.0)


def years_of_experience(experience_text: str) -> float:
    intervals = []
    for m1, y1, m2, y2, present in RANGE_RE.findall(experience_text):
        start = _to_year(m1, y1, False)
        end = TODAY if present else _to_year(m2, y2, True)
        intervals.append((start, end))
    intervals.sort()
    total, cur_start, cur_end = 0.0, None, None
    for s, e in intervals:  # merge overlapping roles so they aren't double counted
        if cur_end is None or s > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = s, e
        else:
            cur_end = max(cur_end, e)
    if cur_end is not None:
        total += cur_end - cur_start
    return round(total, 1)


# ---------------------------------------------------------------------------
# Steps 4-5: scoring
# ---------------------------------------------------------------------------
def screen(cvs: dict[str, str], job: dict) -> list[Result]:
    """Score every CV. `cvs` maps file name -> raw CV text."""
    redacted = {name: redact(text) for name, text in cvs.items()}
    sections = {name: split_sections(t) for name, t in redacted.items()}

    # TF-IDF similarity between the job description and summary + experience
    work_docs = [sections[n].get("SUMMARY", "") + " " + sections[n].get("EXPERIENCE", "") for n in cvs]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vec.fit_transform([job["description"]] + work_docs)
    sims = cosine_similarity(matrix[0], matrix[1:]).ravel()

    results = []
    for (name, sec), sim in zip(sections.items(), sims):
        must = [match_skill(s, sec) for s in job["must_have"]]
        nice = [match_skill(s, sec) for s in job["nice_to_have"]]
        years = years_of_experience(sec.get("EXPERIENCE", ""))

        comp = {
            "must_have": sum(m.credit for m in must) / len(must),
            "nice_to_have": sum(m.credit for m in nice) / len(nice),
            "experience": min(years / job["min_years_experience"], 1.0),
            "similarity": min(sim / 0.30, 1.0),  # 0.30 cosine counts as a full match
        }
        score = 100 * sum(WEIGHTS[k] * v for k, v in comp.items())

        flags = []
        missing_must = [m.skill for m in must if m.credit == 0]
        if missing_must:
            flags.append(f"Missing must-have: {', '.join(missing_must)}")
        listed_only = [m.skill for m in must + nice if m.status == "skills_only"]
        if len(listed_only) >= 3:
            flags.append(f"{len(listed_only)} skills are listed but not shown in experience — check in interview")
        if years < job["min_years_experience"]:
            flags.append(f"Below the {job['min_years_experience']}-year minimum ({years} years)")

        below_min = years < job["min_years_experience"]
        if score >= THRESHOLDS["advance"] and not missing_must and not below_min:
            rec = "Advance"
        elif score >= THRESHOLDS["review"]:
            rec = "Review"
        else:
            rec = "Not now"

        results.append(Result(name, round(score, 1), rec, years, round(float(sim), 3),
                              must, nice, flags, {k: round(v, 2) for k, v in comp.items()}))
    return sorted(results, key=lambda r: r.score, reverse=True)


def keyword_baseline(cvs: dict[str, str], job: dict) -> dict[str, float]:
    """Simple keyword matching, the way many screening filters work. Used for comparison."""
    terms = job["must_have"] + job["nice_to_have"]
    return {name: 100 * sum(t.lower() in text.lower() for t in terms) / len(terms)
            for name, text in cvs.items()}


# ---------------------------------------------------------------------------
# Step 6 (optional): LLM summary
# ---------------------------------------------------------------------------
def llm_summary(result: Result, cv_text: str, job: dict, model: str | None = None) -> str:
    """Ask Claude for a 3-sentence summary and 2 interview questions.

    Needs the `anthropic` package and an ANTHROPIC_API_KEY. Only the redacted CV is sent.
    Falls back to a template summary if no key is set.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return _template_summary(result)
    import anthropic

    client = anthropic.Anthropic()
    prompt = (
        f"You are helping a recruiter screen for: {job['title']}.\n"
        f"Job description: {job['description']}\n\n"
        f"Our screening tool scored this candidate {result.score:.0f}/100.\n"
        f"Score breakdown and evidence:\n{result.explanation()}\n\n"
        f"Redacted CV:\n{redact(cv_text)}\n\n"
        "Write (1) a 3-sentence summary of fit for the recruiter, based only on the CV, and "
        "(2) two interview questions that test the weakest or least-evidenced areas. "
        "Do not change or second-guess the score, and do not mention age, gender, nationality or location."
    )
    msg = client.messages.create(
        model=model or os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text


def _template_summary(result: Result) -> str:
    strong = [m.skill for m in result.must_have + result.nice_to_have if m.status == "experience"]
    weak = [m.skill for m in result.must_have if m.credit < 1]
    text = (f"Scored {result.score:.0f}/100 ({result.recommendation}). "
            f"{result.years_experience} years of experience. "
            f"Shown in work history: {', '.join(strong) or 'none of the target skills'}.")
    if weak:
        text += f"\nSuggested interview question: Tell us about a time you used {weak[0]} at work."
    return text


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def project_root() -> Path:
    """Works with the folder layout (src/, data/cvs/) and with all files in one folder."""
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "src" else here


def data_path(name: str) -> Path:
    """Find a data file such as job_spec.json in data/ or next to this script."""
    root = project_root()
    for candidate in (root / "data" / name, root / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)


def cv_folder() -> Path:
    root = project_root()
    return root / "data" / "cvs" if (root / "data" / "cvs").exists() else root


def output_path(name: str) -> Path:
    root = project_root()
    return root / "outputs" / name if (root / "outputs").exists() else root / name


def load_job(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or data_path("job_spec.json")).read_text(encoding="utf-8"))


def load_cvs(folder: str | Path | None = None) -> dict[str, str]:
    """Load CVs named like 01_name.txt."""
    files = sorted(Path(folder or cv_folder()).glob("[0-9][0-9]_*.txt"))
    return {p.name: p.read_text(encoding="utf-8") for p in files}


if __name__ == "__main__":
    import sys
    job = load_job()
    cvs = load_cvs(sys.argv[1] if len(sys.argv) > 1 else None)
    for r in screen(cvs, job):
        print(r.explanation(), "\n")

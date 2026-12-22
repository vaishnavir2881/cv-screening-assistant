# CV screening assistant

**Problem.** Keyword filters for CV screening are fast, but they reward candidates who paste every buzzword into a
skills list. They miss strong people who describe the same skill in other words ("statistical forecasting" vs
"demand forecasting"), and they can't explain their decisions.

**What I built.** A Python tool that scores CVs against a job spec (a sample Demand Planning Analyst role). It removes
personal details, then checks must-have and nice-to-have skills using a synonym list. Skills shown in work experience
earn full credit; skills only listed under "Skills" earn partial credit. It also counts years of experience from role
dates and measures text similarity to the job description. Each candidate gets a 0-100 score, a recommendation
(Advance / Review / Not now), quoted evidence for each point and interview flags. An optional Claude API step writes
a recruiter summary and interview questions but never changes the score. Tools: Python, pandas, scikit-learn,
Jupyter, pytest, the Claude API, and Claude as a coding assistant.

**How I checked it.** On 12 made-up CVs with sample 1-5 recruiter ratings, the tool matched the ratings far better
than a keyword filter (Spearman 0.93 vs 0.55) and put all four strong candidates in its top four (keyword filter: two).
Changing only names, contact details, city, age or date of birth moved no score. Six unit tests cover the key rules.

**What changed.** The keyword filter's top pick listed every skill but showed none in his work history; the tool ranked
him eighth and flagged him. A strong candidate who used different wording moved from ninth to third. Before real use,
I'd test on more CVs with ratings from several recruiters and check outcomes by group.

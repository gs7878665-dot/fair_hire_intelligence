# TalentLens — Deterministic & Fair AI Resume Screener

TalentLens is a Flask + React web application for resume screening that pairs **deterministic skill-based scoring** with **EU AI Act Article 10 & Article 14 fairness and compliance tooling**.

## Core Features
- **Deterministic Scoring Engine**: Uses `google-genai` (`temperature=0.0` + strict JSON `response_schema`) to extract exact `required_skills_in_jd`, `matched_skills`, `missing_skills`, and `experience_and_project_alignment`, then computes `finalScore = round(0.7 * skillMatchRatio + 0.3 * alignment)` in Python (`Selected` if `>= 65`).
- **Blind Screening (PII Redaction)**: Regex-based redaction removes names, emails, phones, addresses, URLs/LinkedIn, gender pronouns/titles, age/DOB, marital status, nationality, photo references, and graduation years before sending text to Gemini.
- **Counterfactual Fairness Test (`/counterfactual`)**: Evaluates 3 identity-swapped variants in parallel (`ThreadPoolExecutor`) and flags `PASS` if `max_delta <= 3` points.
- **Batch Bias Audit (`/bias-audit`)**: Scores up to 20 resumes in parallel and applies the **four-fifths rule** (`disparate_impact_ratio < 0.8` -> `ADVERSE IMPACT`) against an optional self-reported `demographics.csv` (never sent to the LLM).
- **Explainability & PDF Reporting (`/export-pdf`)**: Displays the exact scoring formula, excluded attributes, human-oversight notice, and exports a ReportLab PDF with EU AI Act Article 10 & Article 14 compliance details.

## Limitations
- **Demographic Data Quality**: The four-fifths bias audit is only as accurate as the self-reported `demographics.csv` provided.
- **Small Sample Sizes**: Groups with fewer than 5 candidates are flagged as *"sample too small to be reliable"*.

## Setup & Testing
```bash
pip install -r requirements.txt
python -m unittest tests/test_fairness.py
python app.py
```
Set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, defaulting to `gemini-3.5-flash-lite`) in `.env`.

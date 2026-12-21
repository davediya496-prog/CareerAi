"""Explainable AI job recommendation engine.

Ranks jobs using a deterministic, multi-signal weighted formula:
  - TF-IDF Cosine Similarity (35%): full resume text vs job title, category, skills, description
  - Skill Overlap (35%): normalized required skills present in the resume
  - Title & Role Alignment (15%): ML predicted category + resume token overlap with job title
  - Experience Alignment (10%): experience years / seniority detected vs job requirement
  - Education Alignment (5%): degree keywords detected vs job expectations

Also provides strict URL validation for external company career links.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config
from modules.skill_extractor import extract_skill_list_from_string, normalize_skill_name
from modules.text_preprocessing import normalize_for_ml

logger = logging.getLogger(__name__)

# Regex helpers for deterministic experience & education extraction
YEARS_EXP_RE = re.compile(r"\b(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)
YEAR_RANGE_RE = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|current|now)\b",
    re.IGNORECASE,
)
EXP_REQ_RANGE_RE = re.compile(r"(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})\s*(?:years?|yrs?)", re.IGNORECASE)
EXP_REQ_SINGLE_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE)

DEGREE_PATTERNS = [
    ("PhD", re.compile(r"\b(?:ph\.?\s?d|doctorate)\b", re.IGNORECASE)),
    ("Master's", re.compile(r"\b(?:m\.?\s?tech|m\.?\s?e\.?|m\.?\s?sc|mca|m\.?\s?s\.?|master'?s?)\b", re.IGNORECASE)),
    ("Bachelor's", re.compile(r"\b(?:b\.?\s?tech|b\.?\s?e\.?|b\.?\s?sc|bca|b\.?\s?s\.?|bachelor'?s?|computer\s+engineering|computer\s+science)\b", re.IGNORECASE)),
    ("Diploma", re.compile(r"\bdiploma\b", re.IGNORECASE)),
]


def validate_application_url(url: str | None) -> tuple[bool, str]:
    """Validate an external job application URL safely.

    Only permits http/https URLs with a real public-style hostname (contains a dot)
    and no control characters, javascript:/data: schemes, or whitespace.
    """
    if not url or not str(url).strip():
        return False, ""
    cleaned = str(url).strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\t", " ")):
        return False, ""
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return False, ""
    if parsed.scheme.lower() not in ("http", "https"):
        return False, ""
    host = (parsed.hostname or "").lower()
    if not host or "." not in host:
        return False, ""
    if host in ("localhost", "127.0.0.1", "0.0.0.0") or host.endswith(".local") or host.endswith(".example"):
        return False, ""
    return True, cleaned


def _estimate_resume_years(resume_text: str) -> tuple[float, bool]:
    """Estimate candidate experience years conservatively from explicit resume text."""
    lower = resume_text.lower()
    has_intern_or_exp = bool(re.search(r"\b(?:intern|internship|engineer|developer|analyst|experience)\b", lower))

    explicit = [int(m.group(1)) for m in YEARS_EXP_RE.finditer(resume_text) if int(m.group(1)) <= 35]
    if explicit:
        return float(max(explicit)), has_intern_or_exp

    ranges = YEAR_RANGE_RE.findall(resume_text)
    if ranges:
        total = 0.0
        for start_s, end_s in ranges[:5]:
            start_y = int(start_s)
            end_y = 2026 if end_s.lower() in ("present", "current", "now") else int(end_s)
            if 1990 <= start_y <= end_y <= 2026:
                span = end_y - start_y
                # Don't overcount a 4-year B.Tech span if no job keywords exist
                if span <= 15:
                    total = max(total, float(span))
        if total > 0:
            return min(total, 10.0), has_intern_or_exp

    return (0.5 if "intern" in lower else 0.0), has_intern_or_exp


def _score_experience_alignment(resume_text: str, exp_required: str) -> tuple[float, str]:
    """Return (0..1 score, honest explanation string) comparing experience signals."""
    cand_years, has_exp_terms = _estimate_resume_years(resume_text)
    req = str(exp_required or "").strip()
    req_low = req.lower()

    if not req or "not specified" in req_low:
        if cand_years >= 1:
            return 0.78, f"Resume mentions ~{cand_years:g} yr(s)/range of experience; role does not specify a fixed requirement."
        if has_exp_terms:
            return 0.68, "Relevant internship/project experience signals detected; role does not specify a fixed requirement."
        return 0.55, "Role does not specify required years of experience; limited experience dates found in resume."

    if any(k in req_low for k in ("fresher", "entry", "junior", "0-1", "0-2", "graduate")):
        if cand_years <= 3:
            return 0.95, f"Strong entry-level alignment (resume ~{cand_years:g} yr(s) vs '{req}')."
        return 0.80, f"Resume exceeds entry-level baseline (~{cand_years:g} yr(s) vs '{req}')."

    m_range = EXP_REQ_RANGE_RE.search(req)
    if m_range:
        lo, hi = int(m_range.group(1)), int(m_range.group(2))
        if lo <= cand_years <= hi + 1:
            return 1.0, f"Resume experience (~{cand_years:g} yr(s)) aligns with required '{req}'."
        if cand_years < lo:
            ratio = max(0.30, (cand_years + 0.5) / (lo + 0.5))
            return round(min(0.85, ratio), 3), f"Role asks for '{req}'; resume reflects ~{cand_years:g} yr(s) (partial fit)."
        return 0.88, f"Resume experience (~{cand_years:g} yr(s)) exceeds required '{req}'."

    m_single = EXP_REQ_SINGLE_RE.search(req)
    if m_single:
        req_y = int(m_single.group(1))
        if cand_years >= req_y:
            return 1.0, f"Resume experience (~{cand_years:g} yr(s)) meets '{req}'."
        ratio = max(0.30, (cand_years + 0.5) / (req_y + 0.5))
        return round(min(0.85, ratio), 3), f"Role asks for '{req}'; resume reflects ~{cand_years:g} yr(s)."

    return 0.65, f"Experience requirement listed as '{req}'."


def _detect_highest_degree(text: str) -> str | None:
    for label, pattern in DEGREE_PATTERNS:
        if pattern.search(text or ""):
            return label
    return None


def _score_education_alignment(resume_text: str, job_desc: str, job_title: str) -> tuple[float, str]:
    """Return (0..1 score, honest explanation string) comparing education qualifications."""
    cand_deg = _detect_highest_degree(resume_text)
    job_deg = _detect_highest_degree(f"{job_title} {job_desc}")
    has_cs_domain = bool(re.search(
        r"\b(?:computer\s+engineering|computer\s+science|software\s+engineering|information\s+technology|data\s+science|electronics|b\.?\s?tech|m\.?\s?tech|bca|mca)\b",
        resume_text or "",
        re.IGNORECASE,
    ))

    if cand_deg:
        domain_note = " in a relevant computing/technical field" if has_cs_domain else ""
        if job_deg:
            rank = {"Diploma": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}
            if rank.get(cand_deg, 0) >= rank.get(job_deg, 0):
                return 1.0, f"{cand_deg} degree detected{domain_note}, meeting the {job_deg}-level expectation."
            return 0.60, f"{cand_deg} degree detected{domain_note}; job mentions {job_deg} preference."
        return (0.95 if has_cs_domain else 0.80), f"{cand_deg} qualification detected{domain_note}."

    if job_deg:
        return 0.35, f"No degree explicitly detected in resume; role mentions {job_deg} qualification."
    return 0.55, "No degree explicitly detected; role does not mandate a specific degree in its text."


def _score_title_alignment(
    resume_lower: str,
    title: str,
    category: str,
    predicted_category: Optional[str],
) -> tuple[float, str]:
    """Return (0..1 score, honest explanation string) for job title & ML category fit."""
    stop = {"and", "the", "for", "with", "of", "in", "to", "a", "an", "sr", "jr"}
    title_tokens = [
        tok for tok in re.findall(r"[a-z0-9+#.]+", title.lower())
        if len(tok) >= 2 and tok not in stop
    ]
    matched_toks = [tok for tok in title_tokens if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", resume_lower)]
    tok_ratio = (len(matched_toks) / len(title_tokens)) if title_tokens else 0.0

    cat_match = False
    if predicted_category and category:
        p = predicted_category.strip().lower()
        c = category.strip().lower()
        cat_match = (p == c) or (p in c) or (c in p)

    score = min(1.0, (0.55 * tok_ratio) + (0.45 if cat_match else 0.15 if category.lower() in resume_lower else 0.0))

    if cat_match and matched_toks:
        note = f"Predicted career '{predicted_category}' aligns with '{category}', and resume mentions: {', '.join(matched_toks[:4])}."
    elif cat_match:
        note = f"ML predicted career '{predicted_category}' directly aligns with role category '{category}'."
    elif matched_toks:
        note = f"Resume matches title keyword(s): {', '.join(matched_toks[:4])}."
    else:
        note = f"Role category is '{category}'; limited direct title keyword overlap."
    return round(score, 3), note


def _build_job_document(job: dict[str, Any]) -> str:
    """Combine job title, category, skills, and description into one searchable document."""
    title = str(job.get("title") or "")
    category = str(job.get("category") or "")
    skills = str(job.get("required_skills") or "")
    desc = str(job.get("description") or "")
    combined = f"{title} {title} {category} {skills} {skills} {desc}"
    return normalize_for_ml(combined, use_spacy=False)


def _display_skill_map(raw_skills_str: str) -> dict[str, str]:
    """Map canonical normalized skill -> readable display label."""
    if not raw_skills_str or str(raw_skills_str).lower() == "nan":
        return {}
    mapping: dict[str, str] = {}
    for token in str(raw_skills_str).replace(";", ",").replace("|", ",").split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        norm = normalize_skill_name(cleaned)
        if norm and norm not in mapping:
            mapping[norm] = cleaned
    return mapping


def recommend_jobs(
    resume_text: str,
    extracted_skills: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    top_n: int = 25,
    predicted_category: Optional[str] = None,
    tfidf_weight: float = 0.35,
    skill_weight: float = 0.35,
    title_weight: float = 0.15,
    experience_weight: float = 0.10,
    education_weight: float = 0.05,
    job_vectorizer_path: str = Config.JOB_VECTORIZER_PATH,
) -> list[dict[str, Any]]:
    """Rank jobs against a resume using explainable multi-signal NLP & skill matching.

    Weights sum to 1.00 (default):
        35% TF-IDF cosine similarity + 35% skill overlap + 15% title/category alignment
        + 10% experience alignment + 5% education alignment.
    """
    if not jobs:
        return []

    resume_ml = normalize_for_ml(resume_text, use_spacy=False)
    resume_lower = (resume_text or "").lower()
    resume_skill_set = {
        normalize_skill_name(s.get("normalized_skill") or s.get("skill_name", ""))
        for s in extracted_skills
        if s.get("normalized_skill") or s.get("skill_name")
    }
    resume_enriched = f"{resume_ml} {' '.join(resume_skill_set)}".strip()

    job_docs = [_build_job_document(job) for job in jobs]

    # Use saved job vectorizer if compatible; otherwise fit fresh on current job corpus
    vectorizer: Optional[TfidfVectorizer] = None
    vec_path = Path(job_vectorizer_path)
    if vec_path.exists():
        try:
            loaded = joblib.load(vec_path)
            if isinstance(loaded, TfidfVectorizer):
                vectorizer = loaded
        except Exception as exc:
            logger.warning("Could not load job TF-IDF vectorizer (%s); refitting on corpus.", exc)

    if vectorizer is not None:
        try:
            job_matrix = vectorizer.transform(job_docs)
            resume_vec = vectorizer.transform([resume_enriched])
        except Exception:
            vectorizer = None

    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=8000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        job_matrix = vectorizer.fit_transform(job_docs)
        resume_vec = vectorizer.transform([resume_enriched])

    similarities = cosine_similarity(resume_vec, job_matrix).flatten()
    if len(similarities) == 0:
        return []

    max_sim = float(np.max(similarities)) if float(np.max(similarities)) > 0 else 1.0

    results: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        raw_cos = float(similarities[idx])
        scaled_cos = min(1.0, (0.65 * (raw_cos / 0.55)) + (0.35 * (raw_cos / max_sim)))

        req_norm_list = extract_skill_list_from_string(job.get("required_skills", ""))
        display_map = _display_skill_map(job.get("required_skills", ""))

        if req_norm_list:
            matching_norm = [s for s in req_norm_list if s in resume_skill_set]
            missing_norm = [s for s in req_norm_list if s not in resume_skill_set]
            skill_overlap = len(matching_norm) / len(req_norm_list)
        else:
            matching_norm = []
            missing_norm = []
            skill_overlap = scaled_cos * 0.6

        title_str = str(job.get("title") or "Untitled Role")
        category_str = str(job.get("category") or "General IT")
        exp_req_str = str(job.get("experience_required") or "Not Specified")
        desc_str = str(job.get("description") or "")

        title_score, title_note = _score_title_alignment(
            resume_lower, title_str, category_str, predicted_category
        )
        exp_score, exp_note = _score_experience_alignment(resume_text, exp_req_str)
        edu_score, edu_note = _score_education_alignment(resume_text, desc_str, title_str)

        # Compute exact weighted contributions summing to match_percentage
        c_tfidf = round(tfidf_weight * scaled_cos * 100.0, 2)
        c_skill = round(skill_weight * skill_overlap * 100.0, 2)
        c_title = round(title_weight * title_score * 100.0, 2)
        c_exp = round(experience_weight * exp_score * 100.0, 2)
        c_edu = round(education_weight * edu_score * 100.0, 2)
        match_pct = round(min(99.0, max(0.0, c_tfidf + c_skill + c_title + c_exp + c_edu)), 2)

        matching_labels = [display_map.get(s, s.title()) for s in matching_norm]
        missing_labels = [display_map.get(s, s.title()) for s in missing_norm]

        # Build concise, factual Explainable AI summary
        reasons = []
        if matching_labels:
            shown = ", ".join(matching_labels[:5])
            extra = f" (+{len(matching_labels) - 5} more)" if len(matching_labels) > 5 else ""
            reasons.append(f"matches {len(matching_labels)} of {len(req_norm_list)} required skills ({shown}{extra})")
        else:
            reasons.append("shows lexical relevance to your resume description even with limited exact required-skill matches")
        reasons.append(f"raw TF-IDF cosine similarity is {round(raw_cos * 100.0, 1)}%")
        if predicted_category and predicted_category.strip().lower() == category_str.strip().lower():
            reasons.append(f"aligns with your ML-predicted career category ({predicted_category})")

        why_text = f"Recommended because this role " + ", ".join(reasons) + "."
        if missing_labels:
            top_miss = ", ".join(missing_labels[:3])
            why_text += f" Adding {top_miss} would strengthen your fit further."

        app_url_raw = job.get("application_url") or ""
        url_valid, url_clean = validate_application_url(app_url_raw)

        explanation = {
            "why_recommended": why_text,
            "score_components": {
                "tfidf_text": {"score": c_tfidf, "max": round(tfidf_weight * 100, 1), "label": "TF-IDF Content Similarity"},
                "skill_overlap": {"score": c_skill, "max": round(skill_weight * 100, 1), "label": "Skill Match Overlap"},
                "title_category": {"score": c_title, "max": round(title_weight * 100, 1), "label": "Title & Category Fit"},
                "experience": {"score": c_exp, "max": round(experience_weight * 100, 1), "label": "Experience Alignment"},
                "education": {"score": c_edu, "max": round(education_weight * 100, 1), "label": "Education Qualification"},
            },
            "formula_summary": (
                f"{c_tfidf:.1f} (TF-IDF) + {c_skill:.1f} (Skills) + {c_title:.1f} (Title/Category) "
                f"+ {c_exp:.1f} (Experience) + {c_edu:.1f} (Education) = {match_pct:.1f}%"
            ),
            "title_alignment_note": title_note,
            "experience_fit": exp_note,
            "education_fit": edu_note,
        }

        results.append({
            "job_id": job.get("id"),
            "title": title_str,
            "category": category_str,
            "company": job.get("company") or "Not Specified in Dataset",
            "location": job.get("location") or "Not Specified",
            "work_mode": job.get("work_mode") or "Not Specified",
            "job_type": job.get("job_type") or "Not Specified",
            "salary_range": job.get("salary_range") or "",
            "experience_required": exp_req_str,
            "required_skills": job.get("required_skills", ""),
            "description": desc_str,
            "application_url": url_clean if url_valid else None,
            "has_valid_url": url_valid,
            "source": job.get("source", "dataset"),
            "match_percentage": match_pct,
            "tfidf_similarity": round(raw_cos, 4),
            "tfidf_similarity_pct": round(raw_cos * 100.0, 2),
            "skill_overlap_score": round(skill_overlap * 100.0, 2),
            "matching_skills": matching_labels,
            "missing_skills": missing_labels,
            "match_explanation": explanation,
        })

    results.sort(key=lambda r: (r["match_percentage"], r["tfidf_similarity"]), reverse=True)
    top_results = results[:top_n]
    for rank, item in enumerate(top_results, start=1):
        item["rank_position"] = rank
    return top_results


def load_jobs_from_csv(csv_path: str = Config.JOBS_DATASET_PATH) -> list[dict[str, Any]]:
    """Fallback loader to read jobs directly from dataset/jobs.csv (used in offline scripts/tests)."""
    path = Path(csv_path)
    if not path.exists():
        return []
    df = pd.read_csv(path).fillna("")
    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        raw_url = str(row.get("application_url") or "").strip()
        records.append({
            "id": int(idx) + 1,
            "external_id": str(row.get("external_id") or f"csv_{idx + 1}"),
            "title": str(row.get("title", "")),
            "category": str(row.get("category", "General IT")),
            "company": str(row.get("company") or "Not Specified in Dataset"),
            "location": str(row.get("location") or "Not Specified"),
            "work_mode": str(row.get("work_mode") or "Not Specified"),
            "job_type": str(row.get("job_type") or "Not Specified"),
            "salary_range": str(row.get("salary_range") or ""),
            "experience_required": str(row.get("experience_required") or "Not Specified"),
            "required_skills": str(row.get("required_skills", "")),
            "description": str(row.get("description", "")),
            "application_url": raw_url or None,
            "source": str(row.get("source", "dataset")),
        })
    return records

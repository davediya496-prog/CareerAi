"""End-to-end resume analysis pipeline connecting parsing, NLP, ML, scoring, and recommendations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from database.db import db_cursor, query_all
from modules.job_recommender import load_jobs_from_csv, recommend_jobs
from modules.resume_classifier import ResumeClassifier
from modules.resume_parser import parse_resume
from modules.resume_scorer import score_resume
from modules.skill_extractor import extract_skills, group_skills_by_category
from modules.skill_gap import analyze_skill_gap
from modules.text_preprocessing import extract_keywords

logger = logging.getLogger(__name__)

_classifier_singleton: Optional[ResumeClassifier] = None


def get_classifier() -> ResumeClassifier:
    global _classifier_singleton
    if _classifier_singleton is None:
        _classifier_singleton = ResumeClassifier()
    return _classifier_singleton


def reload_classifier() -> ResumeClassifier:
    global _classifier_singleton
    _classifier_singleton = ResumeClassifier()
    return _classifier_singleton


def analyze_resume_file(
    file_path: str | Path,
    file_type: str,
    jobs_override: Optional[list[dict[str, Any]]] = None,
    top_n_jobs: int = 25,
) -> dict[str, Any]:
    """Run the complete NLP + ML + scoring + job recommendation pipeline on a file."""
    parsed = parse_resume(file_path, file_type)
    extracted_skills = extract_skills(parsed["raw_text"], sections=parsed["sections"])
    keywords = extract_keywords(parsed["raw_text"], top_n=20)
    score_result = score_resume(parsed, extracted_skills, keywords)

    # ML career category prediction
    clf = get_classifier()
    if clf.is_ready:
        prediction = clf.predict(parsed["cleaned_text"] or parsed["raw_text"], top_k=3)
    else:
        prediction = {
            "predicted_category": "Model Not Trained",
            "confidence": 0.0,
            "top_categories": [],
            "model_name": "Unavailable",
        }

    # Fetch jobs for recommendation (from override, MySQL DB, or CSV fallback)
    jobs = jobs_override
    if jobs is None:
        try:
            jobs = query_all(
                """
                SELECT id, external_id, title, category, company, location,
                       work_mode, job_type, salary_range, experience_required,
                       required_skills, description, application_url, source
                FROM jobs
                WHERE is_active = 1
                ORDER BY id ASC
                """
            )
        except Exception as exc:
            logger.warning("Could not query jobs from DB (%s); falling back to jobs.csv.", exc)
            jobs = load_jobs_from_csv()

    recommendations = recommend_jobs(
        resume_text=parsed["raw_text"],
        extracted_skills=extracted_skills,
        jobs=jobs or [],
        top_n=top_n_jobs,
        predicted_category=prediction["predicted_category"],
    )

    skill_gap = analyze_skill_gap(extracted_skills, recommendations)

    return {
        "parsed": parsed,
        "skills": extracted_skills,
        "skills_by_category": group_skills_by_category(extracted_skills),
        "keywords": keywords,
        "score": score_result,
        "prediction": prediction,
        "recommendations": recommendations,
        "skill_gap": skill_gap,
    }


def persist_analysis_to_db(
    user_id: int,
    original_filename: str,
    stored_filename: str,
    file_type: str,
    file_size_bytes: int,
    analysis: dict[str, Any],
) -> int:
    """Persist resume metadata, extracted skills, ML analysis, recommendations, and history atomically."""
    parsed = analysis["parsed"]
    skills = analysis["skills"]
    keywords = analysis["keywords"]
    score_res = analysis["score"]
    pred = analysis["prediction"]
    recs = analysis["recommendations"]

    top_match_pct = recs[0]["match_percentage"] if recs else None

    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            INSERT INTO resumes
                (user_id, original_filename, stored_filename, file_type, file_size_bytes,
                 raw_text, cleaned_text, candidate_name, candidate_email, candidate_phone,
                 education_summary, experience_summary, projects_summary, certifications_summary)
            VALUES
                (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user_id,
                original_filename[:255],
                stored_filename[:255],
                file_type.lower(),
                int(file_size_bytes),
                parsed["raw_text"],
                parsed["cleaned_text"],
                (parsed.get("candidate_name") or "")[:150] or None,
                (parsed.get("candidate_email") or "")[:180] or None,
                (parsed.get("candidate_phone") or "")[:50] or None,
                parsed.get("education_summary") or None,
                parsed.get("experience_summary") or None,
                parsed.get("projects_summary") or None,
                parsed.get("certifications_summary") or None,
            ),
        )
        resume_id = int(cursor.lastrowid)

        cursor.execute(
            """
            INSERT INTO resume_analysis
                (resume_id, user_id, overall_score, score_breakdown, predicted_category,
                 prediction_confidence, top_categories, strengths, weaknesses, suggestions,
                 extracted_keywords)
            VALUES
                (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                resume_id,
                user_id,
                score_res["overall_score"],
                json.dumps(score_res["score_breakdown"]),
                pred["predicted_category"][:120],
                pred["confidence"],
                json.dumps(pred["top_categories"]),
                json.dumps(score_res["strengths"]),
                json.dumps(score_res["weaknesses"]),
                json.dumps(score_res["suggestions"]),
                json.dumps(keywords),
            ),
        )

        if skills:
            cursor.executemany(
                """
                INSERT INTO extracted_skills
                    (resume_id, skill_name, normalized_skill, skill_category, source_section)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (
                        resume_id,
                        s["skill_name"][:120],
                        s["normalized_skill"][:120],
                        s["skill_category"][:80],
                        s.get("source_section", "general")[:80],
                    )
                    for s in skills
                ],
            )

        if recs:
            rec_rows = []
            for rec in recs:
                if rec.get("job_id") is None:
                    continue
                rec_rows.append((
                    resume_id,
                    int(rec["job_id"]),
                    rec["match_percentage"],
                    rec["tfidf_similarity"],
                    rec["skill_overlap_score"],
                    json.dumps(rec["matching_skills"]),
                    json.dumps(rec["missing_skills"]),
                    json.dumps(rec.get("match_explanation") or {}),
                    int(rec["rank_position"]),
                ))
            if rec_rows:
                cursor.executemany(
                    """
                    INSERT INTO job_recommendations
                        (resume_id, job_id, match_percentage, tfidf_similarity,
                         skill_overlap_score, matching_skills, missing_skills,
                         match_explanation, rank_position)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    rec_rows,
                )

        cursor.execute(
            """
            INSERT INTO analysis_history
                (user_id, resume_id, overall_score, predicted_category,
                 skills_count, top_match_percentage, action_type, notes)
            VALUES (%s, %s, %s, %s, %s, %s, 'resume_analyzed', %s)
            """,
            (
                user_id,
                resume_id,
                score_res["overall_score"],
                pred["predicted_category"][:120],
                len(skills),
                top_match_pct,
                f"Analyzed {original_filename[:120]} ({file_type.upper()})",
            ),
        )

    return resume_id

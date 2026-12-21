"""Transparent, configurable resume scoring engine (out of 100 points).

Every point awarded is deterministic and computed from parsed resume content,
extracted skills, section presence, action verbs, and quantifiable impact metrics.
Weights are configured in Config.SCORING_WEIGHTS (sum = 100).
"""

from __future__ import annotations

import re
from typing import Any

from config import Config

ACTION_VERBS = {
    "developed", "built", "designed", "implemented", "architected", "deployed",
    "engineered", "optimized", "automated", "created", "improved", "reduced",
    "increased", "led", "managed", "collaborated", "integrated", "analyzed",
    "trained", "evaluated", "migrated", "launched", "configured", "tested",
    "secured", "refactored", "accelerated", "delivered", "mentored",
}

QUANTIFIED_METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent|x|\+|k|m|ms|sec|seconds|minutes|hours|users|requests|records|rows|accuracy|f1|projects|clients)\b",
    re.IGNORECASE,
)
YEAR_RANGE_RE = re.compile(
    r"\b(?:19|20)\d{2}\s*(?:-|–|—|to)\s*(?:(?:19|20)\d{2}|present|current|now)\b",
    re.IGNORECASE,
)
CERT_KEYWORDS_RE = re.compile(
    r"\b(?:aws|azure|gcp|google\s+cloud|coursera|udemy|oracle|cisco|ccna|comptia|"
    r"security\+|certified|certification|certificate|microsoft|meta|ibm|nptel|"
    r"red\s+hat|rhcsa|cka|ckad|pmp|scrum|salesforce|tensorflow|deep\s+learning)\b",
    re.IGNORECASE,
)
DEGREE_RE = re.compile(
    r"\b(?:b\.?\s?tech|m\.?\s?tech|b\.?\s?e\.?|m\.?\s?e\.?|b\.?\s?sc|m\.?\s?sc|"
    r"bca|mca|bachelor|master|ph\.?\s?d|diploma|b\.?\s?s\.?|m\.?\s?s\.?)\b",
    re.IGNORECASE,
)


def _clamp(value: float, max_value: float) -> float:
    return round(max(0.0, min(float(value), float(max_value))), 2)


def score_resume(
    parsed_resume: dict[str, Any],
    extracted_skills: list[dict[str, str]],
    keywords: list[dict[str, Any]],
    weights: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute a transparent score out of 100 plus strengths, weaknesses, and suggestions."""
    w = weights or Config.SCORING_WEIGHTS
    raw_text = parsed_resume.get("raw_text", "")
    sections = parsed_resume.get("sections", {})
    word_count = parsed_resume.get("word_count", len(raw_text.split()))

    skills_count = len(extracted_skills)
    skill_categories = {s.get("skill_category", "Technical") for s in extracted_skills}
    prog_langs = [s for s in extracted_skills if "language" in s.get("skill_category", "").lower()]

    # 1. Technical Skills (default max 30)
    max_skills = w["technical_skills"]
    # Scale up to full points at 14+ distinct skills with category breadth bonus
    base_skill_pts = min(skills_count / 14.0, 1.0) * (max_skills * 0.78)
    breadth_pts = min(len(skill_categories) / 5.0, 1.0) * (max_skills * 0.22)
    skills_score = _clamp(base_skill_pts + breadth_pts, max_skills)

    # 2. Work Experience (default max 20)
    max_exp = w["experience"]
    exp_text = sections.get("experience", "")
    exp_words = len(exp_text.split())
    exp_ranges = len(YEAR_RANGE_RE.findall(exp_text or raw_text))
    action_hits = sum(
        1 for v in ACTION_VERBS if re.search(rf"\b{re.escape(v)}\b", exp_text or raw_text, re.I)
    )
    quant_hits = len(QUANTIFIED_METRIC_RE.findall(exp_text or raw_text))

    exp_score = 0.0
    if exp_words >= 30:
        exp_score += max_exp * 0.40
    elif exp_words >= 10:
        exp_score += max_exp * 0.22
    if exp_ranges >= 1:
        exp_score += max_exp * min(0.25, exp_ranges * 0.125)
    exp_score += max_exp * min(0.20, action_hits / 8.0 * 0.20)
    exp_score += max_exp * min(0.15, quant_hits / 3.0 * 0.15)
    exp_score = _clamp(exp_score, max_exp)

    # 3. Projects (default max 15)
    max_proj = w["projects"]
    proj_text = sections.get("projects", "")
    proj_words = len(proj_text.split())
    has_repo = bool(re.search(r"github\.com|gitlab\.com|bitbucket\.org|portfolio|live\s+demo", raw_text, re.I))
    proj_score = 0.0
    if proj_words >= 50:
        proj_score += max_proj * 0.65
    elif proj_words >= 20:
        proj_score += max_proj * 0.42
    elif proj_words >= 5:
        proj_score += max_proj * 0.20
    if has_repo:
        proj_score += max_proj * 0.20
    if re.search(r"\b(?:built|developed|implemented|deployed|designed)\b", proj_text, re.I):
        proj_score += max_proj * 0.15
    proj_score = _clamp(proj_score, max_proj)

    # 4. Education (default max 10)
    max_edu = w["education"]
    edu_text = sections.get("education", "")
    edu_score = 0.0
    if edu_text:
        edu_score += max_edu * 0.45
    if DEGREE_RE.search(edu_text or raw_text):
        edu_score += max_edu * 0.35
    if re.search(r"\b(?:gpa|cgpa|percentage|grade|honors|distinction|\d\.\d{1,2}\s*/\s*(?:4|10))\b", raw_text, re.I):
        edu_score += max_edu * 0.20
    edu_score = _clamp(edu_score, max_edu)

    # 5. Certifications (default max 10)
    max_cert = w["certifications"]
    cert_text = sections.get("certifications", "")
    cert_hits = len(CERT_KEYWORDS_RE.findall(cert_text or ""))
    cert_score = 0.0
    if len(cert_text.split()) >= 5:
        cert_score += max_cert * 0.50
    cert_score += max_cert * min(0.50, cert_hits / 2.0 * 0.50)
    # Mild credit if certifications mentioned elsewhere without dedicated header
    if not cert_text and CERT_KEYWORDS_RE.search(raw_text):
        cert_score = max(cert_score, max_cert * 0.30)
    cert_score = _clamp(cert_score, max_cert)

    # 6. Keywords & ATS Readiness (default max 10)
    max_kw = w["keywords_ats"]
    kw_count = len(keywords)
    kw_score = min(kw_count / 15.0, 1.0) * (max_kw * 0.55)
    # Ideal resume length: 300 - 1100 words
    if 300 <= word_count <= 1100:
        kw_score += max_kw * 0.30
    elif 180 <= word_count <= 1500:
        kw_score += max_kw * 0.18
    else:
        kw_score += max_kw * 0.08
    # Action verb density across entire resume
    total_actions = sum(
        1 for v in ACTION_VERBS if re.search(rf"\b{re.escape(v)}\b", raw_text, re.I)
    )
    kw_score += min(total_actions / 6.0, 1.0) * (max_kw * 0.15)
    kw_score = _clamp(kw_score, max_kw)

    # 7. Contact Info & Formatting (default max 5)
    max_fmt = w["contact_formatting"]
    fmt_score = 0.0
    if parsed_resume.get("candidate_email"):
        fmt_score += max_fmt * 0.30
    if parsed_resume.get("candidate_phone"):
        fmt_score += max_fmt * 0.25
    if parsed_resume.get("candidate_name"):
        fmt_score += max_fmt * 0.20
    if re.search(r"linkedin\.com|github\.com", raw_text, re.I):
        fmt_score += max_fmt * 0.25
    fmt_score = _clamp(fmt_score, max_fmt)

    breakdown = {
        "technical_skills": {"score": skills_score, "max": max_skills, "label": "Technical Skills"},
        "experience": {"score": exp_score, "max": max_exp, "label": "Work Experience"},
        "projects": {"score": proj_score, "max": max_proj, "label": "Projects"},
        "education": {"score": edu_score, "max": max_edu, "label": "Education"},
        "certifications": {"score": cert_score, "max": max_cert, "label": "Certifications"},
        "keywords_ats": {"score": kw_score, "max": max_kw, "label": "Keywords & ATS"},
        "contact_formatting": {"score": fmt_score, "max": max_fmt, "label": "Contact & Formatting"},
    }

    overall = round(sum(item["score"] for item in breakdown.values()), 2)
    overall = min(100.0, max(0.0, overall))

    # Grounded strengths, weaknesses, and improvement suggestions
    strengths: list[str] = []
    weaknesses: list[str] = []
    suggestions: list[str] = []

    if skills_count >= 10:
        strengths.append(
            f"Strong technical breadth with {skills_count} identified skills across {len(skill_categories)} categories."
        )
    elif skills_count >= 5:
        strengths.append(f"Identified {skills_count} relevant technical skills in the resume.")
        suggestions.append(
            "Expand your Technical Skills section with frameworks, databases, cloud tools, and libraries you have genuinely used."
        )
    else:
        weaknesses.append(f"Only {skills_count} recognized technical skills were detected.")
        suggestions.append(
            "Add a clearly labeled 'Technical Skills' section grouped by Languages, Frameworks, Databases, and Tools."
        )

    if prog_langs:
        lang_names = ", ".join(s["skill_name"] for s in prog_langs[:5])
        strengths.append(f"Programming languages clearly highlighted: {lang_names}.")
    else:
        weaknesses.append("No core programming languages were explicitly detected.")

    if exp_score >= max_exp * 0.70:
        strengths.append("Work experience section uses strong action verbs and clear timeline markers.")
    elif exp_words < 20:
        weaknesses.append("Work experience or internship details are minimal or missing a dedicated header.")
        suggestions.append(
            "Add an 'Experience' or 'Internships' section listing role title, organization, date range, and 3-5 impact bullets."
        )
    if quant_hits < 2:
        suggestions.append(
            "Quantify achievements with concrete metrics (e.g., 'improved query latency by 35%' or 'served 1,200+ users')."
        )

    if proj_score >= max_proj * 0.70:
        strengths.append("Projects section clearly documents practical implementation work.")
    elif proj_words < 20:
        weaknesses.append("Projects section is brief or not clearly labeled.")
        suggestions.append(
            "Highlight 2-4 key projects with problem statement, tech stack used, architecture, and measurable outcomes."
        )

    if not has_repo:
        suggestions.append(
            "Include links to your GitHub profile, live demos, or portfolio to strengthen technical credibility."
        )

    if edu_score >= max_edu * 0.75:
        strengths.append("Education credentials and degree details are well presented.")
    else:
        weaknesses.append("Education section could be clearer (degree, institution, graduation year, CGPA/GPA).")
        suggestions.append("Ensure your degree, specialization, university, and graduation year are clearly listed.")

    if cert_score >= max_cert * 0.65:
        strengths.append("Relevant technical certifications or training courses are included.")
    else:
        weaknesses.append("No dedicated Certifications section or recognized credentials were found.")
        suggestions.append(
            "Add industry-recognized certifications relevant to your target role (e.g., AWS, Azure, Google, Cisco, Coursera)."
        )

    if not parsed_resume.get("candidate_email"):
        weaknesses.append("Contact email address could not be extracted.")
        suggestions.append("Place your professional email address near the top of the resume in plain text.")
    if not parsed_resume.get("candidate_phone"):
        weaknesses.append("Phone number could not be extracted.")
        suggestions.append("Include a standard phone number in the header section.")

    if word_count < 250:
        weaknesses.append(f"Resume text is relatively short ({word_count} words).")
        suggestions.append("Aim for roughly 350-850 words of focused, relevant technical content.")
    elif word_count > 1300:
        weaknesses.append(f"Resume text is quite lengthy ({word_count} words) for typical screening.")
        suggestions.append("Condense older or unrelated details to keep the resume concise (1-2 pages).")

    if overall >= 80:
        grade = "Excellent"
    elif overall >= 65:
        grade = "Good"
    elif overall >= 50:
        grade = "Average"
    else:
        grade = "Needs Improvement"

    return {
        "overall_score": overall,
        "grade": grade,
        "score_breakdown": breakdown,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "suggestions": suggestions,
        "stats": {
            "word_count": word_count,
            "skills_count": skills_count,
            "skill_categories_count": len(skill_categories),
            "action_verbs_found": total_actions,
            "quantified_metrics_found": quant_hits,
        },
    }


def build_resume_assistant_feedback(
    parsed_resume: dict[str, Any],
    score_result: dict[str, Any],
    recommendations: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build categorized, factual Resume Improvement Assistant guidance.

    Every suggestion is strictly grounded in the uploaded resume content and
    actual missing skills from matched jobs. Never fabricates experience or claims.
    """
    from collections import Counter

    breakdown = score_result.get("score_breakdown") or {}
    raw_text = parsed_resume.get("raw_text") or ""
    word_count = len(raw_text.split())
    recs = recommendations or []

    items: list[dict[str, Any]] = []

    # 1. Missing relevant skills from actual top matched jobs
    miss_counter: Counter[str] = Counter()
    for r in recs[:8]:
        for sk in (r.get("missing_skills") or []):
            miss_counter[str(sk).strip()] += 1
    if miss_counter:
        top_missing = [sk for sk, _ in miss_counter.most_common(6)]
        items.append({
            "category": "Missing Relevant Skills",
            "icon": "bi-puzzle",
            "priority": "High",
            "badge": "danger",
            "summary": f"Top matched roles frequently request: {', '.join(top_missing)}.",
            "action": (
                "Only add these skills to your resume after genuinely learning or applying them in coursework, "
                "labs, or personal projects—never list unpracticed tools."
            ),
        })

    # 2. Weak resume sections (score < 65% of section max)
    weak_sections = []
    for key, val in breakdown.items():
        mx = float(val.get("max") or 0)
        sc = float(val.get("score") or 0)
        if mx > 0 and (sc / mx) < 0.65:
            weak_sections.append(f"{val.get('label', key)} ({sc:.1f}/{mx:.0f})")
    if weak_sections:
        items.append({
            "category": "Weak Resume Sections",
            "icon": "bi-layers",
            "priority": "High",
            "badge": "warning",
            "summary": f"Sections scoring below 65%: {', '.join(weak_sections)}.",
            "action": "Strengthen each flagged section with concrete headings, structured bullets, and verifiable details.",
        })

    # 3. Project descriptions
    proj_text = (parsed_resume.get("projects_summary") or "").strip()
    proj_words = len(proj_text.split())
    if proj_words < 35:
        items.append({
            "category": "Project Descriptions",
            "icon": "bi-kanban",
            "priority": "Medium",
            "badge": "warning",
            "summary": f"Your Projects section currently contains ~{proj_words} words.",
            "action": (
                "For 2–4 real projects you built, clearly state the problem, tech stack used, your exact role, "
                "and a measurable result (plus a GitHub or live demo link if public)."
            ),
        })
    elif not re.search(r"github\.com|gitlab\.com|portfolio|demo", raw_text, re.IGNORECASE):
        items.append({
            "category": "Project Descriptions",
            "icon": "bi-kanban",
            "priority": "Low",
            "badge": "info",
            "summary": "No GitHub, portfolio, or demo URL was detected.",
            "action": "Add links to real repositories or deployed demos so reviewers can inspect your work.",
        })

    # 4. Experience descriptions
    exp_text = (parsed_resume.get("experience_summary") or "").strip()
    exp_words = len(exp_text.split())
    quant_hits = len(QUANTIFIED_METRIC_RE.findall(exp_text or raw_text))
    if exp_words < 25:
        items.append({
            "category": "Experience Descriptions",
            "icon": "bi-briefcase",
            "priority": "Medium",
            "badge": "warning",
            "summary": "Limited work experience or internship detail was extracted.",
            "action": (
                "Document any genuine internships, lab assistant roles, freelance work, or open-source contributions "
                "using action verbs and dates. If you are a student with no formal experience yet, emphasize academic projects."
            ),
        })
    elif quant_hits < 2:
        items.append({
            "category": "Experience Descriptions",
            "icon": "bi-briefcase",
            "priority": "Medium",
            "badge": "info",
            "summary": f"Only {quant_hits} quantified metric(s) found across your experience/resume text.",
            "action": "Where truthful and measurable, add real numbers (dataset size, latency change, users served, or test count).",
        })

    # 5. Technical skills organization
    skills_item = breakdown.get("technical_skills") or {}
    if float(skills_item.get("score") or 0) < float(skills_item.get("max") or 30) * 0.75:
        items.append({
            "category": "Technical Skills",
            "icon": "bi-code-slash",
            "priority": "Medium",
            "badge": "info",
            "summary": "Technical skills coverage has room to improve.",
            "action": (
                "Group verified skills clearly under sub-headings (Languages, Frameworks, Databases, Cloud/DevOps, Tools) "
                "so both ATS parsers and human recruiters scan them accurately."
            ),
        })

    # 6. ATS compatibility & readability
    ats_notes = []
    if word_count < 250:
        ats_notes.append(f"short length ({word_count} words; target ~350–850)")
    elif word_count > 1200:
        ats_notes.append(f"lengthy text ({word_count} words; consider trimming to 1–2 focused pages)")
    if not parsed_resume.get("candidate_email"):
        ats_notes.append("missing plain-text email address")
    if not parsed_resume.get("candidate_phone"):
        ats_notes.append("missing phone number")
    if ats_notes:
        items.append({
            "category": "ATS Compatibility & Readability",
            "icon": "bi-shield-check",
            "priority": "High" if not parsed_resume.get("candidate_email") else "Medium",
            "badge": "warning",
            "summary": f"Issues detected: {'; '.join(ats_notes)}.",
            "action": "Use standard section titles (Summary, Skills, Experience, Projects, Education), clean single-column text, and avoid embedding text inside images.",
        })
    else:
        items.append({
            "category": "ATS Compatibility & Readability",
            "icon": "bi-shield-check",
            "priority": "Good",
            "badge": "success",
            "summary": f"Good baseline readability ({word_count} words, contact details extracted cleanly).",
            "action": "Keep using plain, selectable PDF/DOCX text and standard section headings when tailoring for specific roles.",
        })

    return items

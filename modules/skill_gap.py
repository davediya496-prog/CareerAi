"""Skill gap analysis comparing candidate skills against recommended jobs."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from modules.skill_extractor import normalize_skill_name

# Curated study topics mapped to normalized technical skills for practical guidance
SKILL_LEARNING_TOPICS: dict[str, str] = {
    "python": "Core syntax, OOP, virtual environments, type hints, and pytest.",
    "sql": "Joins, CTEs, window functions, indexing, and query execution plans.",
    "postgresql": "Schema design, JSONB, indexing (B-tree/GIN), and ACID transactions.",
    "mysql": "Normalization, indexing, stored queries, and performance tuning.",
    "mongodb": "Document modeling, aggregation pipelines, indexing, and schema validation.",
    "nosql": "Key-value/document/column stores, CAP theorem, and modeling trade-offs.",
    "docker": "Images, multi-stage Dockerfiles, volumes, networking, and Docker Compose.",
    "kubernetes": "Pods, Deployments, Services, ConfigMaps, Secrets, and basic Helm charts.",
    "aws": "EC2, S3, IAM, RDS, Lambda, and basic VPC networking.",
    "azure": "App Service, Blob Storage, Azure Functions, IAM, and Monitor.",
    "gcp": "Compute Engine, Cloud Run, Cloud Storage, BigQuery, and IAM.",
    "ci/cd": "Automated linting, unit tests, build artifacts, and GitHub Actions pipelines.",
    "linux": "Shell commands, permissions, systemd services, networking, and log inspection.",
    "git": "Branching strategies, rebasing, pull requests, and conflict resolution.",
    "rest api": "HTTP methods, status codes, pagination, auth tokens, and OpenAPI docs.",
    "fastapi": "Pydantic validation, async endpoints, dependency injection, and OpenAPI.",
    "flask": "Blueprints, Jinja2, CSRF/session security, SQLAlchemy/PyMySQL, and deployment.",
    "django": "Models/ORM, views, templates, Django REST Framework, and auth.",
    "react": "Hooks, component composition, state management, routing, and API integration.",
    "javascript": "ES6+, async/await, DOM events, fetch API, and error handling.",
    "typescript": "Static types, interfaces, generics, narrowing, and strict compiler checks.",
    "node.js": "Event loop, Express routing, middleware, streams, and JWT auth.",
    "machine learning": "Train/val/test splits, feature engineering, regularization, and F1/ROC evaluation.",
    "scikit-learn": "Pipelines, ColumnTransformer, cross-validation, and hyperparameter tuning.",
    "deep learning": "Neural networks, backpropagation, CNN/RNN basics, and dropout/regularization.",
    "pytorch": "Tensors, autograd, Dataset/DataLoader, training loops, and model export.",
    "tensorflow": "Keras Sequential/Functional APIs, callbacks, evaluation, and SavedModel.",
    "nlp": "Tokenization, lemmatization, TF-IDF, embeddings, and text classification.",
    "transformers": "Attention mechanism, fine-tuning pretrained models, and evaluation.",
    "mlops": "Experiment tracking, model versioning, CI for ML, and drift monitoring.",
    "spark": "RDDs vs DataFrames, lazy evaluation, partitioning, and PySpark ETL jobs.",
    "hadoop": "HDFS architecture, distributed storage, and batch processing concepts.",
    "tableau": "Calculated fields, dashboards, filters, and storytelling with KPIs.",
    "power bi": "Power Query, DAX measures, data modeling, and interactive reports.",
    "cybersecurity": "CIA triad, threat modeling, OWASP Top 10, and secure coding basics.",
    "network security": "TCP/IP, firewalls, IDS/IPS, VPNs, and packet inspection with Wireshark.",
    "siem": "Log aggregation, correlation rules, alert triage, and incident timelines.",
    "incident response": "NIST lifecycle (preparation, detection, containment, recovery, lessons learned).",
    "owasp": "SQLi, XSS, CSRF, broken access control, and remediation testing.",
    "penetration testing": "Reconnaissance, vulnerability scanning, exploitation ethics, and reporting.",
    "vulnerability assessment": "CVE/CVSS scoring, patch prioritization, and remediation verification.",
    "microservices": "Service boundaries, API gateways, retries/timeouts, and observability.",
    "testing": "Unit vs integration tests, mocking, edge cases, and coverage reporting.",
    "statistics": "Probability distributions, hypothesis testing, p-values, and confidence intervals.",
    "a/b testing": "Sample size calculation, guardrails, bias checks, and lift interpretation.",
    "data visualization": "Choosing chart types, labeling clearly, and highlighting actionable trends.",
    "feature engineering": "Encoding categoricals, scaling, imputation, and avoiding data leakage.",
}


def analyze_skill_gap(
    extracted_skills: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
    focus_job_id: Optional[int] = None,
) -> dict[str, Any]:
    """Compute existing skills, missing skills, match percentages, and learning priorities.

    When focus_job_id is provided, gap details are centered on that specific job
    while still keeping aggregate market demand across all top recommended jobs.
    """
    existing_map: dict[str, str] = {}
    category_counts: Counter[str] = Counter()

    for skill in extracted_skills:
        display = str(skill.get("skill_name") or skill.get("normalized_skill") or "").strip()
        norm = normalize_skill_name(skill.get("normalized_skill") or display)
        if norm and norm not in existing_map:
            existing_map[norm] = display
            category_counts[str(skill.get("skill_category") or "Technical")] += 1

    if not recommendations:
        return {
            "existing_skills": sorted(existing_map.values()),
            "missing_skills": [],
            "skill_match_percentage": 0.0,
            "learning_priorities": [],
            "role_comparisons": [],
            "focus_job": None,
            "chart_data": {
                "category_labels": list(category_counts.keys()),
                "category_counts": list(category_counts.values()),
                "matched_count": len(existing_map),
                "missing_count": 0,
                "role_labels": [],
                "role_match_pct": [],
                "role_gap_pct": [],
            },
        }

    focus_job = None
    if focus_job_id is not None:
        for rec in recommendations:
            if str(rec.get("job_id")) == str(focus_job_id):
                focus_job = rec
                break

    # Aggregate missing skills and required skills frequency across recommended jobs
    missing_freq: Counter[str] = Counter()
    missing_display: dict[str, str] = {}
    matched_freq: Counter[str] = Counter()
    matched_display: dict[str, str] = {}
    role_comparisons: list[dict[str, Any]] = []

    target_recs = [focus_job] if focus_job else recommendations
    total_jobs = len(target_recs)

    for rec in target_recs:
        m_skills = rec.get("matching_skills") or []
        miss_skills = rec.get("missing_skills") or []
        for s in m_skills:
            n = normalize_skill_name(s)
            if n:
                matched_freq[n] += 1
                matched_display.setdefault(n, s)
        for s in miss_skills:
            n = normalize_skill_name(s)
            if n:
                missing_freq[n] += 1
                missing_display.setdefault(n, s)

    for rec in recommendations[:8]:
        overlap = float(rec.get("skill_overlap_score") or 0.0)
        role_comparisons.append({
            "job_id": rec.get("job_id"),
            "title": rec.get("title", "Role"),
            "match_percentage": round(float(rec.get("match_percentage") or 0.0), 2),
            "skill_overlap_score": round(overlap, 2),
            "gap_percentage": round(max(0.0, 100.0 - overlap), 2),
            "matched_count": len(rec.get("matching_skills") or []),
            "missing_count": len(rec.get("missing_skills") or []),
        })

    # Prioritize missing skills by demand frequency across target roles
    learning_priorities: list[dict[str, Any]] = []
    for norm_skill, freq in missing_freq.most_common(15):
        share = round((freq / total_jobs) * 100.0, 1) if total_jobs else 0.0
        if share >= 60 or (total_jobs == 1 and freq >= 1):
            priority = "High"
            badge = "danger"
        elif share >= 35:
            priority = "Medium"
            badge = "warning"
        else:
            priority = "Low"
            badge = "info"

        topics = SKILL_LEARNING_TOPICS.get(
            norm_skill,
            f"Core fundamentals, hands-on documentation exercises, and one small portfolio project using {missing_display.get(norm_skill, norm_skill.title())}.",
        )
        learning_priorities.append({
            "skill": missing_display.get(norm_skill, norm_skill.title()),
            "demand_count": int(freq),
            "total_jobs": total_jobs,
            "demand_pct": share,
            "priority": priority,
            "badge": badge,
            "topics_to_learn": topics,
            "recommendation": (
                f"Appears in {freq} of {total_jobs} matched role(s); study {topics}"
            ),
        })

    unique_matched_count = len(matched_freq)
    unique_missing_count = len(missing_freq)
    denom = unique_matched_count + unique_missing_count
    if focus_job:
        skill_match_pct = round(float(focus_job.get("skill_overlap_score") or 0.0), 2)
    else:
        skill_match_pct = round((unique_matched_count / denom) * 100.0, 2) if denom > 0 else 0.0

    # Top demanded missing skills for bar chart
    top_missing = learning_priorities[:8]

    return {
        "existing_skills": sorted(existing_map.values(), key=str.lower),
        "matched_target_skills": [matched_display[k] for k, _ in matched_freq.most_common()],
        "missing_skills": [missing_display[k] for k, _ in missing_freq.most_common()],
        "skill_match_percentage": skill_match_pct,
        "learning_priorities": learning_priorities,
        "role_comparisons": role_comparisons,
        "focus_job": focus_job,
        "chart_data": {
            "category_labels": list(category_counts.keys()),
            "category_counts": list(category_counts.values()),
            "matched_count": unique_matched_count,
            "missing_count": unique_missing_count,
            "role_labels": [r["title"][:24] for r in role_comparisons[:6]],
            "role_match_pct": [r["skill_overlap_score"] for r in role_comparisons[:6]],
            "role_gap_pct": [r["gap_percentage"] for r in role_comparisons[:6]],
            "missing_labels": [p["skill"] for p in top_missing],
            "missing_demand": [p["demand_pct"] for p in top_missing],
        },
    }

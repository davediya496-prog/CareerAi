"""Technical and domain skill extraction powered by dataset/skills.csv."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from config import Config

logger = logging.getLogger(__name__)

# Canonical alias mapping for clean normalization across resumes and jobs
SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "tensorflow",
    "node": "node.js",
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue.js",
    "angularjs": "angular",
    "nextjs": "next.js",
    "expressjs": "express.js",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "mssql": "sql server",
    "ms sql": "sql server",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "k8s": "kubernetes",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "rest": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "ci cd": "ci/cd",
    "powerbi": "power bi",
    "html5": "html",
    "css3": "css",
    "oop": "object-oriented programming",
    "oops": "object-oriented programming",
    "dsa": "data structures and algorithms",
    "golang": "go",
    "dotnet": ".net",
    "aspdotnet": "asp.net",
    "springboot": "spring boot",
    "tailwindcss": "tailwind css",
    "cplusplus": "c++",
    "csharp": "c#",
}

# Skills that are very short or collide with common English words require stricter matching
STRICT_CASE_SKILLS = {"R", "C", "Go"}
IGNORED_GENERIC_TERMS = {
    "data", "work", "time", "team", "test", "code", "app", "web", "new", "use",
    "end", "run", "art", "law", "pay", "tax", "map", "plan", "lead", "risk",
    "sale", "sales", "view", "word", "form", "file", "role", "user", "line",
    "call", "help", "task", "goal", "need", "best", "full", "part", "fast",
    "high", "open", "free", "self", "care", "food", "home", "life", "mind",
}


def normalize_skill_name(skill: str) -> str:
    """Normalize a skill string to its canonical lowercase representation."""
    s = re.sub(r"\s+", " ", str(skill or "").strip()).lower()
    s = s.strip(".,;:|/()[]")
    return SKILL_ALIASES.get(s, s)


@lru_cache(maxsize=1)
def load_skill_taxonomy(skills_csv_path: str = Config.SKILLS_DATASET_PATH) -> list[dict[str, str]]:
    """Load curated skill dictionary from dataset/skills.csv."""
    path = Path(skills_csv_path)
    if not path.exists():
        logger.error("Skills dataset missing at %s", path)
        return []

    df = pd.read_csv(path)
    cols_lower = {c.lower().strip(): c for c in df.columns}
    skill_col = cols_lower.get("skill") or cols_lower.get("skill_name") or df.columns[0]
    cat_col = cols_lower.get("category") or cols_lower.get("skill_category")
    norm_col = cols_lower.get("normalized_skill")

    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for _, row in df.iterrows():
        raw_skill = str(row[skill_col]).strip()
        if not raw_skill or raw_skill.lower() == "nan":
            continue
        norm = (
            normalize_skill_name(str(row[norm_col]))
            if norm_col and pd.notna(row[norm_col])
            else normalize_skill_name(raw_skill)
        )
        if not norm or norm in seen or norm in IGNORED_GENERIC_TERMS:
            continue
        if len(norm) == 1 and raw_skill.upper() not in {"C", "R"}:
            continue
        category = (
            str(row[cat_col]).strip()
            if cat_col and pd.notna(row[cat_col]) and str(row[cat_col]).strip()
            else "Technical"
        )
        seen.add(norm)
        records.append({
            "skill_name": raw_skill,
            "normalized_skill": norm,
            "skill_category": category,
        })
    return records


def clear_skill_cache() -> None:
    """Clear cached skill taxonomy (call after refreshing dataset/skills.csv)."""
    load_skill_taxonomy.cache_clear()
    _compiled_patterns.cache_clear()


@lru_cache(maxsize=1)
def _compiled_patterns() -> list[tuple[dict[str, str], re.Pattern[str]]]:
    """Compile boundary-aware regex patterns for every skill (longest first)."""
    taxonomy = load_skill_taxonomy()
    # Build alias lookup back to canonical skill record
    norm_to_rec = {rec["normalized_skill"]: rec for rec in taxonomy}

    entries: list[tuple[str, dict[str, str], bool]] = []
    for rec in taxonomy:
        name = rec["skill_name"]
        is_strict = name in STRICT_CASE_SKILLS
        entries.append((name, rec, is_strict))

    for alias, canon in SKILL_ALIASES.items():
        if canon in norm_to_rec and alias != canon and len(alias) >= 2:
            entries.append((alias, norm_to_rec[canon], False))

    # Sort longer phrases first so "spring boot" matches alongside/before "spring"
    entries.sort(key=lambda item: len(item[0]), reverse=True)

    compiled: list[tuple[dict[str, str], re.Pattern[str]]] = []
    for term, rec, is_strict in entries:
        escaped = re.escape(term)
        # Allow flexible space/hyphen inside multi-word terms
        escaped = escaped.replace(r"\ ", r"[\s\-]+")
        if term.lower() in {"c++", "c#", ".net", "asp.net"}:
            regex_str = r"(?<![A-Za-z0-9])" + escaped + r"(?![A-Za-z0-9])"
        elif is_strict and term == "C":
            # Avoid matching middle initials or "C:" etc.; look for C programming contexts
            regex_str = r"(?<![A-Za-z0-9\+\.#/])C(?=\s*(?:,|/|\||;|\)|programming|language|and\s+C\+\+|/\s*C\+\+|\s*,\s*C\+\+))"
        elif is_strict and term == "R":
            regex_str = r"(?<![A-Za-z0-9\+\.#/])R(?=\s*(?:,|/|\||;|\)|programming|language|studio|shiny))"
        elif is_strict and term == "Go":
            regex_str = r"(?<![A-Za-z0-9])(?:Go|Golang)(?=\s*(?:,|/|\||;|\)|programming|language|developer|backend|microservices))"
        else:
            regex_str = r"(?<![A-Za-z0-9])" + escaped + r"(?![A-Za-z0-9])"

        flags = 0 if is_strict else re.IGNORECASE
        compiled.append((rec, re.compile(regex_str, flags)))
    return compiled


def extract_skills(
    text: str,
    sections: Optional[dict[str, str]] = None,
) -> list[dict[str, str]]:
    """Extract normalized skills from text and tag each with its primary source section."""
    if not text:
        return []

    patterns = _compiled_patterns()
    found: dict[str, dict[str, str]] = {}

    # Prefer checking sections first so we capture provenance
    section_order = ["skills", "projects", "experience", "certifications", "education", "summary", "header"]
    if sections:
        for sec_name in section_order:
            sec_text = sections.get(sec_name, "")
            if not sec_text:
                continue
            for rec, pattern in patterns:
                norm = rec["normalized_skill"]
                if norm in found:
                    continue
                if pattern.search(sec_text):
                    found[norm] = {
                        "skill_name": rec["skill_name"],
                        "normalized_skill": norm,
                        "skill_category": rec["skill_category"],
                        "source_section": sec_name,
                    }

    # Final pass over full text in case anything crossed section boundaries
    for rec, pattern in patterns:
        norm = rec["normalized_skill"]
        if norm in found:
            continue
        if pattern.search(text):
            found[norm] = {
                "skill_name": rec["skill_name"],
                "normalized_skill": norm,
                "skill_category": rec["skill_category"],
                "source_section": "general",
            }

    return sorted(found.values(), key=lambda x: (x["skill_category"], x["skill_name"].lower()))


def extract_skill_list_from_string(skills_str: str) -> list[str]:
    """Parse a comma/semicolon-separated required_skills column into canonical names."""
    if not skills_str or str(skills_str).lower() == "nan":
        return []
    parts = re.split(r"[,;|]+", str(skills_str))
    result: list[str] = []
    seen: set[str] = set()
    for p in parts:
        clean = p.strip()
        if not clean:
            continue
        norm = normalize_skill_name(clean)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def group_skills_by_category(skills: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Group extracted skill records by category for clean UI rendering."""
    grouped: dict[str, list[str]] = {}
    for item in skills:
        cat = item.get("skill_category", "Technical")
        grouped.setdefault(cat, []).append(item["skill_name"])
    return dict(sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])))

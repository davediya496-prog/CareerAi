"""NLP text cleaning, tokenization, stopword removal, lemmatization, and keyword extraction.

Uses NLTK (stopwords, tokenization, WordNet lemmatization) and spaCy (when
en_core_web_sm is installed) with deterministic, transparent processing.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)

# Technical tokens that standard tokenizers/regexes often strip accidentally
PROTECTED_TECH_TERMS = {
    "c++": "cpp",
    "c#": "csharp",
    ".net": "dotnet",
    "asp.net": "aspdotnet",
    "node.js": "nodejs",
    "react.js": "reactjs",
    "vue.js": "vuejs",
    "next.js": "nextjs",
    "express.js": "expressjs",
    "angular.js": "angularjs",
    "three.js": "threejs",
    "d3.js": "d3js",
    "scikit-learn": "scikitlearn",
    "ci/cd": "cicd",
    "pl/sql": "plsql",
    "t-sql": "tsql",
    "rest api": "restapi",
    "tcp/ip": "tcpip",
    "ui/ux": "uiux",
    "power bi": "powerbi",
    "spring boot": "springboot",
    "objective-c": "objectivec",
}

REVERSE_TECH_MAP = {v: k for k, v in PROTECTED_TECH_TERMS.items()}

EXTRA_RESUME_STOPWORDS = {
    "resume", "curriculum", "vitae", "cv", "page", "email", "phone", "mobile",
    "address", "linkedin", "github", "portfolio", "summary", "objective",
    "profile", "experience", "education", "skills", "project", "projects",
    "certification", "certifications", "references", "available", "request",
    "present", "current", "year", "years", "month", "months", "work", "working",
    "worked", "using", "used", "based", "including", "various", "good", "strong",
    "excellent", "knowledge", "ability", "team", "role", "responsibilities",
    "responsible", "developed", "implemented", "created", "built", "designed",
    "managed", "led", "company", "organization", "university", "college",
    "bachelor", "master", "degree", "gpa", "cgpa", "date", "birth", "etc",
    "per", "within", "across", "well", "also", "like", "new", "make", "made",
    "help", "helped", "ensure", "ensuring", "key", "skill", "tool", "tools",
    "technology", "technologies", "environment", "solution", "solutions",
    "system", "systems", "application", "applications", "data", "software",
    "end", "high", "low", "level", "multiple", "related", "field", "hands",
}


def _ensure_nltk_resources() -> None:
    """Download required NLTK corpora lazily if missing (no-op if already present)."""
    import nltk

    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except (LookupError, OSError):
            try:
                nltk.download(pkg, quiet=True)
            except Exception as exc:
                logger.warning("Could not download NLTK package '%s': %s", pkg, exc)


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    _ensure_nltk_resources()
    words: set[str] = set(EXTRA_RESUME_STOPWORDS)
    try:
        from nltk.corpus import stopwords

        words.update(w.lower() for w in stopwords.words("english"))
    except Exception:
        words.update({
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
            "to", "was", "were", "will", "with", "this", "these", "those",
            "or", "but", "if", "not", "can", "into", "over", "after", "before",
            "about", "all", "any", "both", "each", "more", "most", "other",
            "some", "such", "no", "nor", "only", "own", "same", "so", "than",
            "too", "very", "s", "t", "just", "should", "now", "our", "their",
            "my", "your", "i", "we", "they", "you",
        })
    return frozenset(words)


@lru_cache(maxsize=1)
def _get_lemmatizer():
    _ensure_nltk_resources()
    try:
        from nltk.stem import WordNetLemmatizer

        return WordNetLemmatizer()
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_spacy_nlp():
    """Load spaCy en_core_web_sm if installed; return None otherwise."""
    try:
        import spacy

        return spacy.load("en_core_web_sm", disable=["ner"])
    except Exception as exc:
        logger.info("spaCy model en_core_web_sm unavailable (%s); using NLTK pipeline.", exc)
        return None


def clean_raw_text(text: str) -> str:
    """Clean control characters, weird bullets, and excessive whitespace while keeping layout cues."""
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Replace common PDF bullet glyphs with newlines/dashes
    text = re.sub(r"[\u2022\u2023\u25e6\u2043\u2219\u25aa\u25cf\u25cb\uf0b7\uf0a7]", "\n- ", text)
    # Remove URLs except keep domain words subtly? Actually remove raw URL noise for ML text
    text = re.sub(r"[^\x20-\x7E\n\t]", " ", text)
    # Collapse repeated spaces per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return cleaned.strip()


def normalize_for_ml(text: str, use_spacy: bool = False) -> str:
    """Full NLP preprocessing pipeline for TF-IDF vectorization & ML classification.

    Steps:
    1. Lowercase and clean formatting artifacts / URLs / emails.
    2. Protect key technical tokens (C++, C#, Node.js, CI/CD, etc.).
    3. Tokenize.
    4. Remove stopwords and punctuation / short noise tokens.
    5. Lemmatize (spaCy if requested & available, otherwise NLTK WordNetLemmatizer).
    6. Restore technical tokens for readable features.
    """
    if not text:
        return ""

    t = text.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"\S+@\S+", " ", t)
    # Protect technical tokens
    for raw_term, placeholder in PROTECTED_TECH_TERMS.items():
        pattern = r"(?<![a-z0-9])" + re.escape(raw_term) + r"(?![a-z0-9])"
        t = re.sub(pattern, f" {placeholder} ", t)

    # Keep alphanumeric and spaces (preserve standalone 'c' and 'r' only in skill extractor)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return ""

    stop_words = _get_stopwords()
    tokens: list[str] = []

    nlp = get_spacy_nlp() if use_spacy else None
    if nlp is not None:
        doc = nlp(t[:100000])
        for tok in doc:
            lemma = tok.lemma_.lower().strip()
            if not lemma or lemma in stop_words or len(lemma) < 2:
                continue
            tokens.append(REVERSE_TECH_MAP.get(lemma, lemma))
    else:
        lemmatizer = _get_lemmatizer()
        try:
            from nltk.tokenize import word_tokenize

            raw_tokens = word_tokenize(t)
        except Exception:
            raw_tokens = t.split()

        for tok in raw_tokens:
            if tok in stop_words or len(tok) < 2:
                continue
            if tok in REVERSE_TECH_MAP:
                tokens.append(REVERSE_TECH_MAP[tok])
                continue
            if lemmatizer is not None:
                try:
                    lemma = lemmatizer.lemmatize(tok)
                except Exception:
                    lemma = tok
            else:
                lemma = tok
            if lemma not in stop_words and len(lemma) >= 2:
                tokens.append(lemma)

    return " ".join(tokens)


def extract_keywords(text: str, top_n: int = 20, extra_exclude: Optional[set[str]] = None) -> list[dict]:
    """Extract the most informative keywords and bigrams from resume/job text."""
    normalized = normalize_for_ml(text, use_spacy=False)
    if not normalized:
        return []

    stop_words = _get_stopwords()
    exclude = set(extra_exclude or set()) | stop_words
    tokens = [tok for tok in normalized.split() if tok not in exclude and len(tok) >= 3]
    counts = Counter(tokens)

    # Also compute lightweight bigrams of adjacent meaningful tokens
    bigram_counts: Counter[str] = Counter()
    for i in range(len(tokens) - 1):
        a, b = tokens[i], tokens[i + 1]
        if a != b and len(a) >= 3 and len(b) >= 3:
            bigram_counts[f"{a} {b}"] += 1

    results: list[dict] = []
    seen: set[str] = set()
    for word, freq in counts.most_common(top_n * 2):
        if word in seen:
            continue
        seen.add(word)
        results.append({"term": word, "count": int(freq), "type": "unigram"})
        if len(results) >= top_n:
            break

    for phrase, freq in bigram_counts.most_common(5):
        if freq >= 2 and phrase not in seen:
            results.append({"term": phrase, "count": int(freq), "type": "bigram"})

    return results[:top_n]

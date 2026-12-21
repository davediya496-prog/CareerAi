"""Dataset acquisition, cleaning, normalization, and provenance script for CareerAI.

Creates and cleans:
  - dataset/skills.csv
  - dataset/resume_dataset.csv
  - dataset/jobs.csv
  - dataset/dataset_manifest.json  (exact source URLs, SHA-256 checksums, counts, licenses)

Priority order:
  1. Local raw files placed by the user in dataset/raw/
     - dataset/raw/Resume.csv (Kaggle: snehaanbhawal/resume-dataset)
     - dataset/raw/UpdatedResumeDataSet.csv (Kaggle: jillanisofttech/updated-resume-dataset)
     - dataset/raw/jobs.csv or dataset/raw/job_title_des.csv
     - dataset/raw/skills.csv
  2. Publicly accessible GitHub / Hugging Face mirrors of real datasets.

NEVER fabricates fake resume or job records if downloads fail.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = ROOT_DIR / "dataset" / "raw"
DATASET_DIR = ROOT_DIR / "dataset"

# Verified public mirrors for automated acquisition (source & license preserved in manifest)
SKILLS_URLS = [
    {
        "url": "https://raw.githubusercontent.com/OmkarPathak/pyresparser/master/pyresparser/skills.csv",
        "source": "GitHub: OmkarPathak/pyresparser (MIT License)",
        "license": "MIT",
    }
]

RESUME_URLS = [
    {
        "url": "https://huggingface.co/datasets/opensporks/resumes/resolve/main/Resume/Resume.csv",
        "source": "Hugging Face / Kaggle snehaanbhawal/resume-dataset (opensporks/resumes, Resume/Resume.csv)",
        "license": "CC0-1.0 (Public Domain)",
    },
    {
        "url": "https://huggingface.co/datasets/AzharAli05/Resume-Screening-Dataset/resolve/main/dataset.csv",
        "source": "Hugging Face: AzharAli05/Resume-Screening-Dataset",
        "license": "MIT",
    },
]

JOBS_URLS = [
    {
        "url": "https://huggingface.co/datasets/NxtGenIntern/IT_Job_Roles_Skills_Certifications_Dataset/resolve/main/Top_207_IT_Job_Roles_Skills_Dataset.csv",
        "source": "Hugging Face: NxtGenIntern/IT_Job_Roles_Skills_Certifications_Dataset",
        "license": "MIT",
    },
    {
        "url": "https://huggingface.co/datasets/NxtGenIntern/job_titles_and_descriptions/resolve/main/new_jobs.csv",
        "source": "Hugging Face: NxtGenIntern/job_titles_and_descriptions",
        "license": "MIT",
    },
]

# Structured core technical skill categories so every extracted skill gets an accurate domain bucket
CURATED_TECH_CATEGORIES: dict[str, list[str]] = {
    "Programming Languages": [
        "Python", "Java", "JavaScript", "TypeScript", "C", "C++", "C#", "Go",
        "Rust", "Ruby", "PHP", "Swift", "Kotlin", "Scala", "R", "MATLAB",
        "Perl", "Shell Scripting", "Bash", "PowerShell", "Dart", "Objective-C",
        "Groovy", "Solidity", "SQL", "PL/SQL", "T-SQL",
    ],
    "Web & Frameworks": [
        "HTML", "CSS", "Sass", "Bootstrap", "Tailwind CSS", "jQuery",
        "React", "Angular", "Vue.js", "Next.js", "Node.js", "Express.js",
        "Flask", "Django", "FastAPI", "Spring", "Spring Boot", "Hibernate",
        "ASP.NET", ".NET", "Laravel", "Ruby on Rails", "GraphQL", "REST API",
        "WebSockets", "Redux", "Webpack", "Vite", "JSON", "XML", "AJAX",
        "Microservices", "WordPress", "UI/UX", "Figma", "Flutter", "React Native",
        "Android", "iOS", "Selenium", "Streamlit", "Gradio",
    ],
    "Data Science & AI/ML": [
        "Machine Learning", "Deep Learning", "Artificial Intelligence",
        "Natural Language Processing", "Computer Vision", "Data Science",
        "Data Analysis", "Data Mining", "Data Visualization", "Data Engineering",
        "Statistical Modeling", "Statistics", "Probability", "Linear Algebra",
        "Pandas", "NumPy", "SciPy", "Scikit-learn", "TensorFlow", "Keras",
        "PyTorch", "XGBoost", "LightGBM", "CatBoost", "Hugging Face",
        "Transformers", "spaCy", "NLTK", "OpenCV", "Matplotlib", "Seaborn",
        "Plotly", "Power BI", "Tableau", "Excel", "ETL", "Apache Spark",
        "PySpark", "Hadoop", "Hive", "Kafka", "Airflow", "dbt", "Snowflake",
        "BigQuery", "LLM", "LangChain", "RAG", "Feature Engineering",
        "Time Series", "A/B Testing", "Reinforcement Learning", "MLflow", "MLOps",
    ],
    "Databases": [
        "MySQL", "PostgreSQL", "SQLite", "MongoDB", "Redis", "Oracle",
        "SQL Server", "MariaDB", "Cassandra", "DynamoDB", "Elasticsearch",
        "Firebase", "Firestore", "Neo4j", "Supabase", "CouchDB", "InfluxDB",
        "Database Design", "NoSQL", "RDBMS",
    ],
    "Cloud & DevOps": [
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "Ansible",
        "Jenkins", "GitHub Actions", "GitLab CI", "CI/CD", "Linux", "Ubuntu",
        "Unix", "Nginx", "Apache", "Helm", "Prometheus", "Grafana", "ELK Stack",
        "Datadog", "CloudFormation", "VPC", "EC2", "S3", "AWS Lambda", "ECS",
        "EKS", "IAM", "DevOps", "Site Reliability Engineering", "Virtualization",
        "VMware", "Heroku", "Vercel", "Netlify", "Serverless", "OpenShift",
    ],
    "Cybersecurity & Networking": [
        "Cybersecurity", "Network Security", "Information Security",
        "Penetration Testing", "Ethical Hacking", "Vulnerability Assessment",
        "SIEM", "Splunk", "Wireshark", "Nmap", "Metasploit", "Burp Suite",
        "OWASP", "Firewall", "IDS/IPS", "VPN", "TCP/IP", "DNS", "HTTP", "HTTPS",
        "SSL/TLS", "OAuth", "JWT", "Cryptography", "Incident Response",
        "SOC Analysis", "Threat Intelligence", "Malware Analysis", "ISO 27001",
        "NIST", "SOC 2", "Active Directory", "LDAP", "Zero Trust", "Forensics",
        "Kali Linux", "Risk Assessment",
    ],
    "Tools & Engineering Practices": [
        "Git", "GitHub", "GitLab", "Bitbucket", "Jira", "Confluence", "Postman",
        "Swagger", "VS Code", "PyCharm", "IntelliJ IDEA", "Eclipse", "Jupyter",
        "Google Colab", "Maven", "Gradle", "npm", "pip", "pytest", "JUnit",
        "Unit Testing", "Integration Testing", "TDD", "Agile", "Scrum", "Kanban",
        "SDLC", "Object-Oriented Programming", "Design Patterns",
        "Data Structures and Algorithms", "System Design", "API Development",
        "Debugging", "Code Review", "Technical Documentation", "Troubleshooting",
        "Problem Solving", "Communication", "Team Leadership", "Project Management",
        "Blockchain", "Web3", "Smart Contracts", "Arduino", "Raspberry Pi", "IoT",
    ],
}

# Normalize noisy source category names into clean, consistent labels
CATEGORY_NORMALIZATION = {
    "data science": "Data Scientist",
    "data scientist": "Data Scientist",
    "machine learning": "Machine Learning Engineer",
    "machine learning engineer": "Machine Learning Engineer",
    "ml engineer": "Machine Learning Engineer",
    "ai engineer": "Machine Learning Engineer",
    "python developer": "Python Developer",
    "python": "Python Developer",
    "java developer": "Java Developer",
    "java": "Java Developer",
    "web designing": "Web Developer",
    "web developer": "Web Developer",
    "frontend developer": "Web Developer",
    "full stack developer": "Web Developer",
    "php developer": "Web Developer",
    "react developer": "Web Developer",
    "node js developer": "Web Developer",
    "software engineer": "Software Engineer",
    "software developer": "Software Engineer",
    "dotnet developer": "Software Engineer",
    ".net developer": "Software Engineer",
    "information-technology": "Software Engineer",
    "information technology": "Software Engineer",
    "engineering": "Software Engineer",
    "devops engineer": "Cloud Engineer",
    "cloud engineer": "Cloud Engineer",
    "aws cloud engineer": "Cloud Engineer",
    "network security engineer": "Cybersecurity Analyst",
    "cybersecurity": "Cybersecurity Analyst",
    "cyber security": "Cybersecurity Analyst",
    "security analyst": "Cybersecurity Analyst",
    "database": "Database Administrator",
    "hadoop": "Data Engineer",
    "etl developer": "Data Engineer",
    "big data": "Data Engineer",
    "testing": "QA Engineer",
    "automation testing": "QA Engineer",
    "sap developer": "SAP Consultant",
    "blockchain": "Blockchain Developer",
    "ios developer": "Mobile Developer",
    "android developer": "Mobile Developer",
    "business analyst": "Business Analyst",
}

TECH_ROLE_KEYWORDS: dict[str, list[str]] = {
    "Data Scientist": ["data scientist", "data science", "analytics", "statistician", "data analyst"],
    "Machine Learning Engineer": ["machine learning", "ml engineer", "deep learning", "nlp", "computer vision", "ai engineer", "artificial intelligence"],
    "Python Developer": ["python developer", "python engineer", "django", "flask", "fastapi"],
    "Java Developer": ["java developer", "java engineer", "spring boot", "j2ee", "hibernate"],
    "Web Developer": ["web developer", "web design", "frontend", "front end", "front-end", "backend", "back end", "back-end", "full stack", "fullstack", "react", "angular", "vue", "node.js", "nodejs", "php", "javascript", "ui/ux", "wordpress"],
    "Cybersecurity Analyst": ["security", "cyber", "penetration", "ethical hack", "soc ", "infosec", "vulnerability", "network security", "firewall"],
    "Cloud Engineer": ["cloud", "devops", "aws", "azure", "gcp", "kubernetes", "docker", "sre", "site reliability", "terraform", "infrastructure"],
    "Data Engineer": ["data engineer", "etl", "spark", "hadoop", "airflow", "pipeline", "big data", "snowflake", "bigquery"],
    "Database Administrator": ["database admin", "dba", "oracle", "sql server", "mysql admin", "postgresql"],
    "Mobile Developer": ["android", "ios ", "flutter", "react native", "swift", "kotlin", "mobile app"],
    "QA Engineer": ["qa ", "quality assurance", "tester", "test engineer", "selenium", "automation test", "sdet"],
    "Software Engineer": ["software engineer", "software developer", "programmer", "systems engineer", ".net", "c++", "c#", "golang", "application developer"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def try_download(candidates: list[dict[str, str]], dest_path: Path, timeout: int = 35) -> dict[str, str] | None:
    """Attempt downloading from public mirror URLs in order."""
    headers = {"User-Agent": "CareerAI-Academic-Project/1.0"}
    for entry in candidates:
        url = entry["url"]
        logger.info("Trying download: %s", url)
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code == 200 and len(resp.content) > 500:
                text_preview = resp.content[:200].decode("utf-8", errors="ignore").lower()
                if "<html" in text_preview or "<!doctype html" in text_preview:
                    logger.warning("URL returned HTML instead of CSV: %s", url)
                    continue
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(resp.content)
                logger.info("Downloaded %d bytes from %s", len(resp.content), url)
                return entry
            logger.warning("HTTP %s (size=%d) from %s", resp.status_code, len(resp.content), url)
        except Exception as exc:
            logger.warning("Download failed for %s: %s", url, exc)
    return None


def infer_category_from_text(title: str, description: str = "") -> str:
    combined = f"{title} {description[:300]}".lower()
    # First check title strictly
    t_low = title.lower()
    for cat, kws in TECH_ROLE_KEYWORDS.items():
        if any(kw in t_low for kw in kws):
            return cat
    for cat, kws in TECH_ROLE_KEYWORDS.items():
        if any(kw in combined for kw in kws):
            return cat
    return "Software Engineer"


def normalize_category(raw_cat: str, text_fallback: str = "") -> str:
    low = re.sub(r"[\s_\-]+", " ", str(raw_cat or "").strip().lower())
    if low in CATEGORY_NORMALIZATION:
        return CATEGORY_NORMALIZATION[low]
    # Check partial keyword matches
    for key, val in CATEGORY_NORMALIZATION.items():
        if key in low:
            return val
    if text_fallback:
        inferred = infer_category_from_text(raw_cat, text_fallback)
        if inferred:
            return inferred
    return str(raw_cat).strip().title() if str(raw_cat).strip() else "General IT"


def prepare_skills() -> dict[str, Any]:
    """Build clean dataset/skills.csv from curated taxonomy + optional public pyresparser CSV."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    raw_skills_path = RAW_DIR / "skills_raw.csv"
    source_meta: dict[str, str] = {
        "source": "Curated IT/CS taxonomy (supplemented when external skills.csv is available)",
        "license": "MIT / Project Taxonomy",
    }

    if (RAW_DIR / "skills.csv").exists():
        raw_skills_path = RAW_DIR / "skills.csv"
        source_meta = {"source": "Local file dataset/raw/skills.csv", "license": "User-provided"}
    elif not raw_skills_path.exists():
        dl = try_download(SKILLS_URLS, raw_skills_path)
        if dl:
            source_meta = dl

    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    # 1. Start with strongly categorized technical skills
    for category, skill_list in CURATED_TECH_CATEGORIES.items():
        for skill in skill_list:
            norm = skill.strip().lower()
            if norm and norm not in seen:
                seen.add(norm)
                rows.append({
                    "skill_name": skill.strip(),
                    "normalized_skill": norm,
                    "category": category,
                    "source": "CareerAI Tech Taxonomy",
                })

    # 2. Merge additional valid skills from downloaded public skills.csv (e.g. pyresparser)
    external_added = 0
    if raw_skills_path.exists():
        try:
            content = raw_skills_path.read_text(encoding="utf-8", errors="ignore").strip()
            # pyresparser skills.csv is a single comma-separated row of skills!
            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            raw_tokens: list[str] = []
            if len(lines) <= 2 and "," in lines[0]:
                raw_tokens = [tok.strip() for tok in content.replace("\n", ",").split(",")]
            else:
                df_raw = pd.read_csv(raw_skills_path)
                col = df_raw.columns[0]
                raw_tokens = [str(v).strip() for v in df_raw[col].dropna().tolist()]

            tech_keep_re = re.compile(
                r"(?:sql|python|java|script|react|angular|vue|node|flask|django|spring|"
                r"cloud|aws|azure|gcp|docker|kube|linux|unix|git|api|rest|graph|xml|json|"
                r"html|css|php|ruby|perl|scala|spark|hadoop|hive|kafka|tensor|torch|"
                r"scikit|pandas|numpy|keras|nlp|machine|learning|cyber|security|network|"
                r"cisco|vmware|oracle|mysql|postgres|mongo|redis|selenium|jenkins|agile|"
                r"scrum|jira|devops|terraform|ansible|matlab|r\b|tableau|power\s?bi|excel|"
                r"blockchain|flutter|kotlin|swift|android|ios|dotnet|\.net|c\+\+|c#|bash|"
                r"shell|sas|spss|etl|bi\b|sap|salesforce|crm|erp|testing|qa\b|firewall|siem)",
                re.I,
            )
            for tok in raw_tokens:
                clean = re.sub(r"\s+", " ", tok).strip(" \"'.,;:")
                norm = clean.lower()
                if (
                    not clean
                    or len(clean) < 2
                    or len(clean) > 45
                    or norm in seen
                    or not tech_keep_re.search(clean)
                ):
                    continue
                if re.search(r"\d{3,}", clean):
                    continue
                seen.add(norm)
                rows.append({
                    "skill_name": clean.title() if clean.islower() and len(clean) > 3 else clean,
                    "normalized_skill": norm,
                    "category": "Technical (External Taxonomy)",
                    "source": source_meta["source"],
                })
                external_added += 1
        except Exception as exc:
            logger.warning("Could not parse raw skills file: %s", exc)

    out_path = DATASET_DIR / "skills.csv"
    df_out = pd.DataFrame(rows).drop_duplicates(subset=["normalized_skill"])
    df_out.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved %d skills to %s (external merged: %d)", len(df_out), out_path, external_added)

    return {
        "file": "dataset/skills.csv",
        "rows": int(len(df_out)),
        "external_skills_merged": int(external_added),
        "source": source_meta["source"],
        "license": source_meta.get("license", "Unknown"),
        "sha256": sha256_file(out_path),
    }


def _find_resume_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    cols_lower = {c.lower().strip(): c for c in df.columns}
    text_col = None
    for candidate in ("resume_str", "resume", "resume_text", "text", "description"):
        if candidate in cols_lower:
            text_col = cols_lower[candidate]
            break
    cat_col = None
    for candidate in ("category", "label", "job_category", "role"):
        if candidate in cols_lower:
            cat_col = cols_lower[candidate]
            break
    return text_col, cat_col


def prepare_resumes() -> dict[str, Any]:
    """Acquire, clean, deduplicate, and normalize dataset/resume_dataset.csv."""
    raw_file = None
    source_meta: dict[str, str] = {}

    for local_name in ("Resume.csv", "UpdatedResumeDataSet.csv", "resume_dataset.csv"):
        candidate = RAW_DIR / local_name
        if candidate.exists() and candidate.stat().st_size > 1000:
            raw_file = candidate
            source_meta = {
                "source": f"Local file dataset/raw/{local_name}",
                "license": "Check original Kaggle dataset license",
            }
            break

    if raw_file is None:
        dl_dest = RAW_DIR / "resume_downloaded.csv"
        if dl_dest.exists() and dl_dest.stat().st_size > 1000:
            raw_file = dl_dest
            source_meta = {
                "source": "Cached download in dataset/raw/resume_downloaded.csv",
                "license": "CC0-1.0 / Public Dataset",
            }
        else:
            dl = try_download(RESUME_URLS, dl_dest)
            if dl:
                raw_file = dl_dest
                source_meta = dl

    if raw_file is None:
        logger.error(
            "FAILED to obtain a real resume dataset automatically. "
            "Please download Resume.csv from https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset "
            "and place it at %s, then re-run this script.",
            RAW_DIR / "Resume.csv",
        )
        return {
            "file": "dataset/resume_dataset.csv",
            "status": "missing",
            "rows": 0,
            "instructions": (
                "Download from https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset "
                "and place Resume.csv inside dataset/raw/Resume.csv"
            ),
        }

    # Try reading with UTF-8 fallback to latin1
    try:
        df = pd.read_csv(raw_file, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(raw_file, encoding="latin1")

    logger.info("Loaded raw resume dataset: %s | shape=%s | cols=%s", raw_file.name, df.shape, list(df.columns))
    text_col, cat_col = _find_resume_columns(df)
    if not text_col or not cat_col:
        raise ValueError(f"Could not identify text/category columns in {raw_file}. Found: {list(df.columns)}")

    cleaned_df = pd.DataFrame({
        "resume_text": df[text_col].astype(str),
        "original_category": df[cat_col].astype(str).str.strip(),
    })

    # Clean whitespace and remove broken/empty/short rows
    before_rows = len(cleaned_df)
    cleaned_df["resume_text"] = cleaned_df["resume_text"].apply(
        lambda s: re.sub(r"\s+", " ", re.sub(r"[^\x20-\x7E]", " ", s)).strip()
    )
    cleaned_df = cleaned_df[cleaned_df["resume_text"].str.len() >= 80]
    cleaned_df = cleaned_df[cleaned_df["original_category"].str.len() >= 2]
    cleaned_df = cleaned_df.drop_duplicates(subset=["resume_text"])

    # Create normalized career category while also keeping original label for transparency
    cleaned_df["category"] = cleaned_df.apply(
        lambda r: normalize_category(r["original_category"]), axis=1
    )

    # Filter out ultra-rare classes (< 5 samples) that break stratified train/test splitting
    counts = cleaned_df["category"].value_counts()
    valid_cats = counts[counts >= 5].index
    cleaned_df = cleaned_df[cleaned_df["category"].isin(valid_cats)].reset_index(drop=True)
    cleaned_df.insert(0, "id", [f"res_{i + 1}" for i in range(len(cleaned_df))])
    cleaned_df["source"] = source_meta["source"]

    out_path = DATASET_DIR / "resume_dataset.csv"
    cleaned_df.to_csv(out_path, index=False, encoding="utf-8")

    cat_dist = {k: int(v) for k, v in cleaned_df["category"].value_counts().to_dict().items()}
    logger.info(
        "Cleaned resume_dataset.csv: %d -> %d rows across %d categories",
        before_rows,
        len(cleaned_df),
        len(cat_dist),
    )

    return {
        "file": "dataset/resume_dataset.csv",
        "status": "ready",
        "raw_rows": int(before_rows),
        "rows": int(len(cleaned_df)),
        "duplicates_removed": int(before_rows - len(cleaned_df)),
        "categories_count": int(len(cat_dist)),
        "category_distribution": cat_dist,
        "source": source_meta["source"],
        "license": source_meta.get("license", "Unknown"),
        "sha256": sha256_file(out_path),
    }


def _extract_experience_str(text: str) -> str:
    m = re.search(
        r"\b(\d{1,2}\s*(?:\+|to|\-)\s*\d{0,2}\s*years?|\d{1,2}\+?\s*years?\s+(?:of\s+)?experience)\b",
        str(text or ""),
        re.IGNORECASE,
    )
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    if re.search(r"\b(fresher|entry[\s\-]level|intern|junior)\b", str(text or ""), re.I):
        return "0-1 years (Entry Level)"
    if re.search(r"\b(senior|lead|principal|staff)\b", str(text or ""), re.I):
        return "4+ years (Senior)"
    return "Not Specified"


def prepare_jobs() -> dict[str, Any]:
    """Acquire, clean, extract skills, and normalize dataset/jobs.csv."""
    from modules.skill_extractor import clear_skill_cache, extract_skills

    clear_skill_cache()

    raw_file = None
    source_meta: dict[str, str] = {}

    for local_name in ("jobs.csv", "job_title_des.csv", "job_descriptions.csv"):
        candidate = RAW_DIR / local_name
        if candidate.exists() and candidate.stat().st_size > 1000:
            raw_file = candidate
            source_meta = {
                "source": f"Local file dataset/raw/{local_name}",
                "license": "User-provided public dataset",
            }
            break

    if raw_file is None:
        dl_files: list[tuple[Path, dict[str, str]]] = []
        headers = {"User-Agent": "CareerAI-Academic-Project/1.0"}
        for idx, entry in enumerate(JOBS_URLS):
            dest = RAW_DIR / f"jobs_source_{idx + 1}.csv"
            if dest.exists() and dest.stat().st_size > 1000:
                dl_files.append((dest, entry))
                continue
            try:
                logger.info("Trying jobs download: %s", entry["url"])
                resp = requests.get(entry["url"], headers=headers, timeout=35)
                if resp.status_code == 200 and len(resp.content) > 500:
                    dest.write_bytes(resp.content)
                    dl_files.append((dest, entry))
                    logger.info("Downloaded %d bytes -> %s", len(resp.content), dest.name)
            except Exception as exc:
                logger.warning("Download failed for %s: %s", entry["url"], exc)

        if dl_files:
            dfs = []
            sources = []
            for p, meta in dl_files:
                try:
                    sub = pd.read_csv(p, encoding="utf-8")
                except UnicodeDecodeError:
                    sub = pd.read_csv(p, encoding="latin1")
                sub["_source"] = meta["source"]
                dfs.append(sub)
                sources.append(meta["source"])
            combined_raw = pd.concat(dfs, ignore_index=True)
            merged_raw_path = RAW_DIR / "jobs_merged_raw.csv"
            combined_raw.to_csv(merged_raw_path, index=False, encoding="utf-8")
            raw_file = merged_raw_path
            source_meta = {
                "source": " + ".join(sources),
                "license": "MIT",
            }

    if raw_file is None:
        logger.error(
            "FAILED to obtain a real jobs dataset automatically. "
            "Place a job descriptions CSV inside %s and re-run this script.",
            RAW_DIR / "jobs.csv",
        )
        return {
            "file": "dataset/jobs.csv",
            "status": "missing",
            "rows": 0,
            "instructions": "Place a public job descriptions CSV at dataset/raw/jobs.csv and re-run prepare_dataset.py",
        }

    try:
        df = pd.read_csv(raw_file, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(raw_file, encoding="latin1")

    logger.info("Loaded raw jobs dataset: %s | shape=%s | cols=%s", raw_file.name, df.shape, list(df.columns))
    cols_lower = {c.lower().strip(): c for c in df.columns}

    title_col = next((cols_lower[c] for c in ("job title", "title", "job_title", "position", "role") if c in cols_lower), None)
    desc_col = next((cols_lower[c] for c in ("job description", "description", "job_description", "summary", "text") if c in cols_lower), None)
    comp_col = next((cols_lower[c] for c in ("company", "company_name", "employer", "organization") if c in cols_lower), None)
    loc_col = next((cols_lower[c] for c in ("location", "city", "job_location") if c in cols_lower), None)
    exp_col = next((cols_lower[c] for c in ("experience", "experience_required", "exp") if c in cols_lower), None)
    skills_col = next((cols_lower[c] for c in ("skills", "required_skills", "key skills") if c in cols_lower), None)

    if not title_col or not desc_col:
        raise ValueError(f"Could not detect title/description columns in {raw_file}. Found: {list(df.columns)}")

    before_rows = len(df)
    df = df.dropna(subset=[title_col, desc_col]).copy()
    df[title_col] = df[title_col].astype(str).str.strip().apply(
        lambda t: t.title() if t.isupper() and len(t) > 4 else t
    )
    df[desc_col] = df[desc_col].astype(str).apply(lambda s: re.sub(r"\s+", " ", s).strip())
    df = df[(df[title_col].str.len() >= 2) & (df[desc_col].str.len() >= 30)]
    df["_norm_title"] = df[title_col].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df["_richness"] = df[desc_col].str.len() + (df[skills_col].fillna("").astype(str).str.len() if skills_col else 0)
    df = df.sort_values("_richness", ascending=False).drop_duplicates(subset=["_norm_title"], keep="first")
    df = df.drop(columns=["_norm_title", "_richness"])

    # Cap huge datasets at 1,500 diverse records for snappy MySQL & cosine similarity on student hardware
    if len(df) > 1500:
        df = df.sample(n=1500, random_state=42).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    records: list[dict[str, str]] = []
    for idx, row in df.iterrows():
        title = str(row[title_col]).strip()
        desc = str(row[desc_col]).strip()
        company = str(row[comp_col]).strip() if comp_col and pd.notna(row[comp_col]) and str(row[comp_col]).strip() else "Not Specified in Dataset"
        location = str(row[loc_col]).strip() if loc_col and pd.notna(row[loc_col]) and str(row[loc_col]).strip() else "Not Specified"
        exp = str(row[exp_col]).strip() if exp_col and pd.notna(row[exp_col]) and str(row[exp_col]).strip() else _extract_experience_str(desc)

        if skills_col and pd.notna(row[skills_col]) and str(row[skills_col]).strip():
            raw_sk = str(row[skills_col]).strip()
        else:
            extracted = extract_skills(f"{title}\n{desc}")
            raw_sk = ", ".join(s["skill_name"] for s in extracted[:14])

        category = infer_category_from_text(title, desc)
        row_source = str(row["_source"]) if "_source" in df.columns and pd.notna(row.get("_source")) else source_meta["source"]
        records.append({
            "external_id": f"job_{idx + 1}",
            "title": title[:200],
            "normalized_title": re.sub(r"\s+", " ", title.lower()).strip()[:160],
            "category": category,
            "company": company[:200],
            "location": location[:150],
            "experience_required": exp[:100],
            "required_skills": raw_sk,
            "description": desc[:4000],
            "source": row_source[:180],
        })

    out_path = DATASET_DIR / "jobs.csv"
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_path, index=False, encoding="utf-8")

    cat_dist = {k: int(v) for k, v in df_out["category"].value_counts().to_dict().items()}
    logger.info("Saved %d cleaned jobs to %s across %d categories", len(df_out), out_path, len(cat_dist))

    return {
        "file": "dataset/jobs.csv",
        "status": "ready",
        "raw_rows": int(before_rows),
        "rows": int(len(df_out)),
        "duplicates_or_invalid_removed": int(max(0, before_rows - len(df_out))),
        "categories_count": int(len(cat_dist)),
        "category_distribution": cat_dist,
        "source": source_meta["source"],
        "license": source_meta.get("license", "Unknown"),
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    logger.info("=== CareerAI Dataset Preparation Started ===")
    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
    }

    manifest["datasets"]["skills"] = prepare_skills()
    manifest["datasets"]["resumes"] = prepare_resumes()
    manifest["datasets"]["jobs"] = prepare_jobs()

    manifest_path = DATASET_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote manifest to %s", manifest_path)

    # Report clearly if any compulsory dataset is missing
    missing = [k for k, v in manifest["datasets"].items() if v.get("status") == "missing"]
    if missing:
        logger.warning("Missing datasets requiring manual placement: %s", missing)
        sys.exit(2)

    logger.info("=== Dataset Preparation Completed Successfully ===")


if __name__ == "__main__":
    main()

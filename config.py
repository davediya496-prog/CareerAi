import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base application configuration loaded from environment variables."""

    BASE_DIR = BASE_DIR
    SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    FLASK_ENV = os.getenv("FLASK_ENV", "development")
    DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("1", "true", "yes")
    DEMO_MODE = os.getenv("DEMO_MODE", "False").lower() in ("1", "true", "yes")

    # MySQL configuration
    MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "careerai_db")

    # File upload settings (no fixed application size limit; bounded by disk/memory/proxy)
    UPLOAD_FOLDER = str((BASE_DIR / os.getenv("UPLOAD_FOLDER", "uploads")).resolve())
    ALLOWED_EXTENSIONS = {"pdf", "docx"}
    MAX_CONTENT_LENGTH = None
    UPLOAD_STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MB streaming buffer

    # OCR fallback settings for scanned / image-based PDFs
    OCR_ENABLED = os.getenv("OCR_ENABLED", "True").lower() in ("1", "true", "yes")
    OCR_RENDER_DPI = int(os.getenv("OCR_RENDER_DPI", "220"))
    OCR_LANG = os.getenv("OCR_LANG", "eng")
    OCR_MIN_TEXT_CHARS = int(os.getenv("OCR_MIN_TEXT_CHARS", "80"))
    TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()

    # Paths for datasets and ML artifacts
    DATASET_DIR = str(BASE_DIR / "dataset")
    MODELS_DIR = str(BASE_DIR / "models")
    STATIC_IMAGES_DIR = str(BASE_DIR / "static" / "images")

    RESUME_DATASET_PATH = str(BASE_DIR / "dataset" / "resume_dataset.csv")
    JOBS_DATASET_PATH = str(BASE_DIR / "dataset" / "jobs.csv")
    SKILLS_DATASET_PATH = str(BASE_DIR / "dataset" / "skills.csv")

    CLASSIFIER_MODEL_PATH = str(BASE_DIR / "models" / "resume_classifier.pkl")
    VECTORIZER_MODEL_PATH = str(BASE_DIR / "models" / "tfidf_vectorizer.pkl")
    JOB_VECTORIZER_PATH = str(BASE_DIR / "models" / "job_tfidf_vectorizer.pkl")
    MODEL_METRICS_PATH = str(BASE_DIR / "models" / "model_metrics.json")

    # Session and CSRF security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "False").lower() in (
        "1",
        "true",
        "yes",
    )
    SESSION_COOKIE_SAMESITE = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600

    # Transparent Resume Scoring Weights (sum = 100)
    SCORING_WEIGHTS = {
        "technical_skills": 30,
        "experience": 20,
        "projects": 15,
        "education": 10,
        "certifications": 10,
        "keywords_ats": 10,
        "contact_formatting": 5,
    }


class TestingConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SESSION_COOKIE_SECURE = False

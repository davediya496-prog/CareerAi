"""Initialize the MySQL database schema, import jobs.csv, and seed the admin account."""

from __future__ import annotations

import logging
import getpass
import re
import os
import sys
from pathlib import Path

import pandas as pd
from werkzeug.security import generate_password_hash

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config
from database.db import db_cursor, execute, query_one

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def apply_schema() -> None:
    """Execute database/schema.sql statement by statement."""
    schema_path = ROOT_DIR / "database" / "schema.sql"
    sql_text = schema_path.read_text(encoding="utf-8")

    # Strip SQL comment lines safely and split on semicolons
    lines = [
        line for line in sql_text.splitlines()
        if not line.strip().startswith("--")
    ]
    cleaned = "\n".join(lines)
    statements = [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]

    if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", Config.MYSQL_DATABASE):
        raise SystemExit("Check MYSQL_DATABASE in .env (letters, digits and underscores only).")
    statements = [sql.replace("`careerai_db`", f"`{Config.MYSQL_DATABASE}`") for sql in statements]
    with db_cursor(commit=True, include_database=False) as cursor:
        for stmt in statements:
            cursor.execute(stmt)
    logger.info("Applied schema from %s (%d statements).", schema_path.name, len(statements))


def new_password():
    while True:
        password = getpass.getpass("New admin password (hidden, 10+ characters with letters and digits): ")
        if len(password) >= 10 and any(c.isalpha() for c in password) and any(c.isdigit() for c in password):
            if password == getpass.getpass("Confirm password: "):
                return password
        print("Requirements or confirmation failed. Try again.")


def reset_admin():
    email = os.getenv("ADMIN_EMAIL", "admin@careerai.local").strip().lower()
    row = query_one("SELECT id FROM users WHERE email=%s AND role='admin' AND is_active=1", (email,))
    if not row:
        raise SystemExit("No active administrator with that ADMIN_EMAIL. Check .env and setup.")
    print("Resetting local administrator:", email)
    execute("UPDATE users SET password_hash=%s WHERE id=%s AND role='admin' AND is_active=1",
            (generate_password_hash(new_password()), row["id"]))
    print("Password updated. Sign in with", email)


def seed_admin_user() -> None:
    """Create default admin user from environment variables if not already present."""
    admin_email = os.getenv("ADMIN_EMAIL", "admin@careerai.local").strip().lower()
    admin_name = os.getenv("ADMIN_NAME", "CareerAI Administrator").strip()
    existing = query_one("SELECT id, role FROM users WHERE email = %s", (admin_email,))
    if existing:
        if existing["role"] != "admin":
            raise SystemExit("That email belongs to a regular user. Choose another ADMIN_EMAIL in .env.")
        logger.info("Existing admin %s kept. Run RESET_ADMIN.bat if needed.", admin_email)
        return

    print("Creating administrator:", admin_email)
    admin_password = os.getenv("ADMIN_PASSWORD", "")
    if admin_password in ("", "change-this-strong-password", "Admin@12345"):
        admin_password = new_password()
    pw_hash = generate_password_hash(admin_password)
    execute(
        """
        INSERT INTO users (full_name, email, password_hash, role, headline)
        VALUES (%s, %s, %s, 'admin', %s)
        """,
        (admin_name, admin_email, pw_hash, "System Administrator"),
    )
    logger.info("Created admin user: %s", admin_email)


def import_jobs_csv() -> int:
    """Import dataset/jobs.csv into the MySQL jobs table idempotently via external_id."""
    jobs_path = Path(Config.JOBS_DATASET_PATH)
    if not jobs_path.exists():
        logger.warning("jobs.csv not found at %s. Run prepare_dataset.py first.", jobs_path)
        return 0

    df = pd.read_csv(jobs_path).fillna("")
    if df.empty:
        return 0

    sql = """
        INSERT INTO jobs
            (external_id, title, normalized_title, category, company, location,
             work_mode, job_type, salary_range, experience_required,
             required_skills, description, application_url, source, is_active)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 1)
        ON DUPLICATE KEY UPDATE
            title = VALUES(title),
            normalized_title = VALUES(normalized_title),
            category = VALUES(category),
            company = VALUES(company),
            location = VALUES(location),
            work_mode = VALUES(work_mode),
            job_type = VALUES(job_type),
            salary_range = COALESCE(NULLIF(VALUES(salary_range), ''), salary_range),
            experience_required = VALUES(experience_required),
            required_skills = VALUES(required_skills),
            description = VALUES(description),
            application_url = COALESCE(NULLIF(VALUES(application_url), ''), application_url),
            source = VALUES(source)
    """

    valid_work_modes = {"Remote", "Hybrid", "On-site", "Not Specified"}
    rows = []
    for idx, r in df.iterrows():
        ext_id = str(r.get("external_id") or f"job_{idx + 1}")[:120]
        title = str(r.get("title") or "Untitled Role")[:200]
        norm_title = str(r.get("normalized_title") or title.lower())[:160]
        category = str(r.get("category") or "Software Engineer")[:120]
        company = str(r.get("company") or "Not Specified in Dataset")[:200]
        location = str(r.get("location") or "Not Specified")[:150]
        wm_raw = str(r.get("work_mode") or "Not Specified").strip()
        work_mode = wm_raw if wm_raw in valid_work_modes else "Not Specified"
        job_type = str(r.get("job_type") or "Not Specified").strip()[:60] or "Not Specified"
        salary_range = str(r.get("salary_range") or "").strip()[:120] or None
        exp = str(r.get("experience_required") or "Not Specified")[:100]
        skills = str(r.get("required_skills") or "")
        desc = str(r.get("description") or "")[:4000]
        app_url = str(r.get("application_url") or "").strip()[:1000] or None
        source = str(r.get("source") or "dataset")[:180]
        rows.append((
            ext_id, title, norm_title, category, company, location,
            work_mode, job_type, salary_range, exp, skills, desc, app_url, source,
        ))

    with db_cursor(commit=True) as cursor:
        cursor.executemany(sql, rows)

    total = query_one("SELECT COUNT(*) AS cnt FROM jobs")
    count = int(total["cnt"]) if total else len(rows)
    logger.info("Imported/updated %d job entries. Total jobs in DB: %d", len(rows), count)
    return count


def main() -> None:
    logger.info("=== CareerAI Database Initialization ===")
    apply_schema()
    seed_admin_user()
    import_jobs_csv()
    logger.info("=== Database Initialization Complete ===")


if __name__ == "__main__":
    if sys.argv[1:] == ["--reset-admin"]:
        reset_admin()
    elif sys.argv[1:] == ["--setup"]:
        apply_schema()
        seed_admin_user()
        if not query_one("SELECT id FROM jobs LIMIT 1"):
            import_jobs_csv()
    else:
        main()

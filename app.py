"""CareerAI – AI-Powered Resume Analyzer & Intelligent Job Recommendation System.

Main Flask application entry point with authentication, resume upload & parsing,
NLP/ML analysis, TF-IDF job recommendations, skill gap analysis, and admin panel.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from functools import wraps
from pathlib import Path
from typing import Any

import pymysql

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from config import Config
from database.db import check_connection, db_cursor, execute, parse_json_field, query_all, query_one
from modules.job_recommender import recommend_jobs, validate_application_url
from modules.pipeline import analyze_resume_file, get_classifier, persist_analysis_to_db
from modules.resume_scorer import build_resume_assistant_feedback
from modules.skill_extractor import group_skills_by_category
from modules.skill_gap import analyze_skill_gap

ALLOWED_APPLICATION_STATUSES = ("Interested", "Applied", "Under Review", "Interview", "Selected", "Rejected")
ALLOWED_WORK_MODES = ("Remote", "Hybrid", "On-site", "Not Specified")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def create_app(config_class=Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    CSRFProtect(app)

    # ------------------------------------------------------------------
    # Helpers & Decorators
    # ------------------------------------------------------------------

    def allowed_file(filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]

    def get_current_user() -> dict[str, Any] | None:
        uid = session.get("user_id")
        if not uid:
            return None
        try:
            user = query_one(
                "SELECT id, full_name, email, role, headline, location, phone, is_active, created_at FROM users WHERE id = %s",
                (uid,),
            )
            if not user or not user.get("is_active", 1):
                session.clear()
                return None
            return user
        except Exception:
            return None

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not session.get("user_id"):
                flash("Please sign in to access this page.", "warning")
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)

        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not session.get("user_id"):
                flash("Please sign in with an administrator account.", "warning")
                return redirect(url_for("login", next=request.path))
            if session.get("user_role") != "admin":
                flash("Administrator access is required for that page.", "danger")
                return redirect(url_for("dashboard"))
            return view(*args, **kwargs)

        return wrapped

    def load_resume_bundle(resume_id: int, user_id: int, is_admin: bool = False) -> dict[str, Any] | None:
        """Load a resume plus its analysis, skills, and job recommendations with ownership check."""
        if is_admin:
            resume = query_one("SELECT * FROM resumes WHERE id = %s", (resume_id,))
        else:
            resume = query_one(
                "SELECT * FROM resumes WHERE id = %s AND user_id = %s",
                (resume_id, user_id),
            )
        if not resume:
            return None

        analysis = query_one("SELECT * FROM resume_analysis WHERE resume_id = %s", (resume_id,))
        if analysis:
            analysis["score_breakdown"] = parse_json_field(analysis.get("score_breakdown"), {})
            analysis["top_categories"] = parse_json_field(analysis.get("top_categories"), [])
            analysis["strengths"] = parse_json_field(analysis.get("strengths"), [])
            analysis["weaknesses"] = parse_json_field(analysis.get("weaknesses"), [])
            analysis["suggestions"] = parse_json_field(analysis.get("suggestions"), [])
            analysis["extracted_keywords"] = parse_json_field(analysis.get("extracted_keywords"), [])

        skills = query_all(
            """
            SELECT skill_name, normalized_skill, skill_category, source_section
            FROM extracted_skills
            WHERE resume_id = %s
            ORDER BY skill_category ASC, skill_name ASC
            """,
            (resume_id,),
        )

        recommendations = query_all(
            """
            SELECT jr.id AS rec_id, jr.job_id, jr.match_percentage, jr.tfidf_similarity,
                   jr.skill_overlap_score, jr.matching_skills, jr.missing_skills,
                   jr.match_explanation, jr.rank_position,
                   j.title, j.category, j.company, j.location, j.work_mode, j.job_type,
                   j.salary_range, j.experience_required, j.required_skills,
                   j.description, j.application_url, j.source
            FROM job_recommendations jr
            INNER JOIN jobs j ON j.id = jr.job_id
            WHERE jr.resume_id = %s
            ORDER BY jr.rank_position ASC
            """,
            (resume_id,),
        )
        for rec in recommendations:
            rec["matching_skills"] = parse_json_field(rec.get("matching_skills"), [])
            rec["missing_skills"] = parse_json_field(rec.get("missing_skills"), [])
            rec["match_explanation"] = parse_json_field(rec.get("match_explanation"), {})
            rec["tfidf_similarity_pct"] = round(float(rec.get("tfidf_similarity") or 0.0) * 100.0, 2)
            url_ok, url_clean = validate_application_url(rec.get("application_url"))
            rec["has_valid_url"] = url_ok
            rec["application_url"] = url_clean if url_ok else None

        saved_rows = query_all("SELECT job_id FROM saved_jobs WHERE user_id = %s", (user_id,))
        saved_job_ids = {int(r["job_id"]) for r in saved_rows}
        app_rows = query_all(
            "SELECT id, job_id, status, application_type, applied_at FROM job_applications WHERE user_id = %s",
            (user_id,),
        )
        applied_jobs_map = {int(r["job_id"]): r for r in app_rows}

        return {
            "resume": resume,
            "analysis": analysis,
            "skills": skills,
            "skills_by_category": group_skills_by_category(skills),
            "recommendations": recommendations,
            "saved_job_ids": saved_job_ids,
            "applied_jobs_map": applied_jobs_map,
        }

    def refresh_recommendations_for_resume(resume_id: int, user_id: int, top_n: int = 25) -> None:
        """Recompute and persist multi-signal Explainable AI job recommendations for an existing resume."""
        resume = query_one("SELECT id, raw_text FROM resumes WHERE id = %s AND user_id = %s", (resume_id, user_id))
        if not resume:
            return
        analysis = query_one("SELECT predicted_category FROM resume_analysis WHERE resume_id = %s", (resume_id,))
        skills = query_all(
            "SELECT skill_name, normalized_skill, skill_category, source_section FROM extracted_skills WHERE resume_id = %s",
            (resume_id,),
        )
        jobs = query_all(
            """
            SELECT id, external_id, title, category, company, location, work_mode,
                   job_type, salary_range, experience_required, required_skills,
                   description, application_url, source
            FROM jobs
            WHERE is_active = 1
            ORDER BY id ASC
            """
        )
        if not jobs:
            return
        recs = recommend_jobs(
            resume_text=resume["raw_text"],
            extracted_skills=skills,
            jobs=jobs,
            top_n=top_n,
            predicted_category=analysis["predicted_category"] if analysis else None,
        )
        with db_cursor(commit=True) as cursor:
            cursor.execute("DELETE FROM job_recommendations WHERE resume_id = %s", (resume_id,))
            if recs:
                cursor.executemany(
                    """
                    INSERT INTO job_recommendations
                        (resume_id, job_id, match_percentage, tfidf_similarity,
                         skill_overlap_score, matching_skills, missing_skills,
                         match_explanation, rank_position)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            resume_id,
                            int(rec["job_id"]),
                            rec["match_percentage"],
                            rec["tfidf_similarity"],
                            rec["skill_overlap_score"],
                            json.dumps(rec["matching_skills"]),
                            json.dumps(rec["missing_skills"]),
                            json.dumps(rec.get("match_explanation") or {}),
                            int(rec["rank_position"]),
                        )
                        for rec in recs
                        if rec.get("job_id") is not None
                    ],
                )

    def build_assistant_for_bundle(bundle: dict[str, Any]) -> list[dict[str, Any]]:
        if not bundle or not bundle.get("resume") or not bundle.get("analysis"):
            return []
        parsed_stub = {
            "raw_text": bundle["resume"].get("raw_text") or "",
            "projects_summary": bundle["resume"].get("projects_summary") or "",
            "experience_summary": bundle["resume"].get("experience_summary") or "",
            "candidate_email": bundle["resume"].get("candidate_email"),
            "candidate_phone": bundle["resume"].get("candidate_phone"),
        }
        return build_resume_assistant_feedback(
            parsed_stub,
            {"score_breakdown": bundle["analysis"].get("score_breakdown") or {}},
            bundle.get("recommendations") or [],
        )

    def load_dataset_manifest() -> dict[str, Any]:
        manifest_path = Path(app.config["DATASET_DIR"]) / "dataset_manifest.json"
        if manifest_path.exists():
            try:
                return json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    @app.context_processor
    def inject_globals():
        return {
            "current_user": get_current_user(),
            "app_name": "CareerAI",
        }

    @app.after_request
    def set_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    # ------------------------------------------------------------------
    # Public & Auth Routes
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        clf_metrics = get_classifier().get_metrics()
        manifest = load_dataset_manifest()
        stats = {
            "total_jobs": 0,
            "total_resumes_dataset": manifest.get("datasets", {}).get("resumes", {}).get("rows", 0),
            "total_skills_taxonomy": manifest.get("datasets", {}).get("skills", {}).get("rows", 0),
            "model_accuracy": round(clf_metrics.get("accuracy", 0.0) * 100, 1) if clf_metrics else None,
            "model_name": clf_metrics.get("best_model_name") if clf_metrics else None,
            "num_classes": clf_metrics.get("num_classes") if clf_metrics else 0,
        }
        try:
            row = query_one("SELECT COUNT(*) AS cnt FROM jobs WHERE is_active = 1")
            if row:
                stats["total_jobs"] = int(row["cnt"])
        except Exception:
            stats["total_jobs"] = manifest.get("datasets", {}).get("jobs", {}).get("rows", 0)
        return render_template("index.html", stats=stats)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user_id"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            errors: list[str] = []
            if len(full_name) < 2 or len(full_name) > 120:
                errors.append("Please enter your full name (2-120 characters).")
            if not EMAIL_REGEX.match(email):
                errors.append("Please provide a valid email address.")
            if len(password) < 8:
                errors.append("Password must be at least 8 characters long.")
            if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
                errors.append("Password must include both letters and numbers.")
            if password != confirm_password:
                errors.append("Password and confirmation do not match.")

            if not errors:
                existing = query_one("SELECT id FROM users WHERE email = %s", (email,))
                if existing:
                    errors.append("An account with this email address already exists.")

            if errors:
                for err in errors:
                    flash(err, "danger")
                return render_template("register.html", form_data={"full_name": full_name, "email": email})

            pw_hash = generate_password_hash(password)
            user_id = execute(
                "INSERT INTO users (full_name, email, password_hash, role) VALUES (%s, %s, %s, 'user')",
                (full_name, email, pw_hash),
            )
            session.clear()
            session["user_id"] = user_id
            session["user_name"] = full_name
            session["user_role"] = "user"
            flash("Account created successfully! Upload your resume to get started.", "success")
            return redirect(url_for("dashboard"))

        return render_template("register.html", form_data={})

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("user_id"):
            return redirect(url_for("admin_dashboard" if session.get("user_role") == "admin" else "dashboard"))

        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")

            if not email or not password:
                flash("Email and password are required.", "danger")
                return render_template("login.html", email=email)

            user = query_one(
                "SELECT id, full_name, email, password_hash, role, is_active FROM users WHERE email = %s",
                (email,),
            )
            valid = False
            if user and user.get("password_hash"):
                try:
                    valid = check_password_hash(user["password_hash"], password)
                except (ValueError, TypeError):
                    logger.warning("Invalid password hash format for user ID %s", user["id"])
            if not valid:
                flash("Invalid email address or password.", "danger")
                return render_template("login.html", email=email)

            if not user.get("is_active", 1):
                flash("Your account has been deactivated. Contact an administrator.", "danger")
                return render_template("login.html", email=email)

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["user_role"] = user["role"]
            flash(f"Welcome back, {user['full_name']}!", "success")

            next_url = request.args.get("next", "")
            if next_url and next_url.startswith("/") and not next_url.startswith("//"):
                return redirect(next_url)
            if user["role"] == "admin":
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("dashboard"))

        return render_template("login.html", email="")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        flash("You have been signed out safely.", "info")
        return redirect(url_for("index"))

    # ------------------------------------------------------------------
    # User Dashboard & Core AI Features
    # ------------------------------------------------------------------

    @app.route("/dashboard")
    @login_required
    def dashboard():
        user_id = session["user_id"]
        stats_row = query_one(
            """
            SELECT COUNT(*) AS total_resumes,
                   COALESCE(AVG(ra.overall_score), 0) AS avg_score
            FROM resumes r
            LEFT JOIN resume_analysis ra ON ra.resume_id = r.id
            WHERE r.user_id = %s
            """,
            (user_id,),
        )
        latest = query_one(
            """
            SELECT r.id AS resume_id, r.original_filename, r.uploaded_at,
                   ra.overall_score, ra.predicted_category, ra.prediction_confidence
            FROM resumes r
            INNER JOIN resume_analysis ra ON ra.resume_id = r.id
            WHERE r.user_id = %s
            ORDER BY r.uploaded_at DESC, r.id DESC
            LIMIT 1
            """,
            (user_id,),
        )
        recent_history = query_all(
            """
            SELECT h.id, h.resume_id, h.overall_score, h.predicted_category,
                   h.skills_count, h.top_match_percentage, h.created_at,
                   r.original_filename, r.file_type
            FROM analysis_history h
            INNER JOIN resumes r ON r.id = h.resume_id
            WHERE h.user_id = %s
            ORDER BY h.created_at DESC, h.id DESC
            LIMIT 6
            """,
            (user_id,),
        )

        top_recommendations: list[dict[str, Any]] = []
        skill_gap_summary: dict[str, Any] | None = None
        saved_job_ids: set[int] = set()
        applied_jobs_map: dict[int, dict[str, Any]] = {}
        assistant_feedback: list[dict[str, Any]] = []
        latest_resume_id: int | None = None

        if latest:
            latest_resume_id = int(latest["resume_id"])
            bundle = load_resume_bundle(latest_resume_id, user_id)
            if bundle:
                if bundle["recommendations"] and not bundle["recommendations"][0].get("match_explanation"):
                    refresh_recommendations_for_resume(latest_resume_id, user_id, top_n=25)
                    bundle = load_resume_bundle(latest_resume_id, user_id)
                top_recommendations = bundle["recommendations"][:5]
                skill_gap_summary = analyze_skill_gap(bundle["skills"], bundle["recommendations"])
                saved_job_ids = bundle["saved_job_ids"]
                applied_jobs_map = bundle["applied_jobs_map"]
                assistant_feedback = build_assistant_for_bundle(bundle)

        saved_count = int(query_one("SELECT COUNT(*) AS c FROM saved_jobs WHERE user_id = %s", (user_id,))["c"])
        applications_count = int(query_one("SELECT COUNT(*) AS c FROM job_applications WHERE user_id = %s", (user_id,))["c"])
        applications_preview = query_all(
            """
            SELECT ja.id, ja.job_id, ja.status, ja.application_type, ja.applied_at,
                   ja.match_percentage, j.title, j.company, j.location
            FROM job_applications ja
            INNER JOIN jobs j ON j.id = ja.job_id
            WHERE ja.user_id = %s
            ORDER BY ja.applied_at DESC
            LIMIT 4
            """,
            (user_id,),
        )
        saved_jobs_preview = query_all(
            """
            SELECT sj.job_id, sj.saved_at, j.title, j.company, j.location, j.job_type, j.application_url
            FROM saved_jobs sj
            INNER JOIN jobs j ON j.id = sj.job_id
            WHERE sj.user_id = %s
            ORDER BY sj.saved_at DESC
            LIMIT 4
            """,
            (user_id,),
        )
        for sj in saved_jobs_preview:
            ok, clean = validate_application_url(sj.get("application_url"))
            sj["has_valid_url"] = ok
            sj["application_url"] = clean if ok else None

        # Chronological score trend for Chart.js
        trend_rows = list(reversed(recent_history))
        chart_trend = {
            "labels": [r["created_at"].strftime("%b %d") if r["created_at"] else f"#{r['resume_id']}" for r in trend_rows],
            "scores": [float(r["overall_score"]) for r in trend_rows],
        }

        return render_template(
            "dashboard.html",
            total_resumes=int(stats_row["total_resumes"]) if stats_row else 0,
            avg_score=round(float(stats_row["avg_score"]), 1) if stats_row else 0.0,
            latest=latest,
            latest_resume_id=latest_resume_id,
            recent_history=recent_history,
            top_recommendations=top_recommendations,
            skill_gap_summary=skill_gap_summary,
            chart_trend=chart_trend,
            saved_job_ids=saved_job_ids,
            applied_jobs_map=applied_jobs_map,
            saved_count=saved_count,
            saved_jobs_preview=saved_jobs_preview,
            applications_count=applications_count,
            applications_preview=applications_preview,
            assistant_feedback=assistant_feedback,
        )

    def save_upload_streaming(file_storage, dest_path: Path, expected_length: int | None = None) -> int:
        """Stream an uploaded file to a temp file in chunks, then atomically move to dest_path.

        Avoids loading the entire file into RAM and guards against insufficient disk space.
        Returns the exact number of bytes written.
        """
        upload_dir = dest_path.parent
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Pre-check available disk storage against client-reported Content-Length (if provided)
        try:
            free_bytes = shutil.disk_usage(upload_dir).free
        except OSError:
            free_bytes = None

        if free_bytes is not None:
            if free_bytes <= 0 or (expected_length is not None and expected_length > free_bytes):
                raise OSError(
                    errno.ENOSPC,
                    "Insufficient disk storage available to save this uploaded file.",
                )

        chunk_size = int(app.config.get("UPLOAD_STREAM_CHUNK_SIZE", 1024 * 1024))
        total_bytes = 0
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(upload_dir),
                prefix=".upload_",
                suffix=".part",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                src = file_storage.stream
                if hasattr(src, "seek"):
                    try:
                        src.seek(0)
                    except (OSError, ValueError):
                        pass
                while True:
                    chunk = src.read(chunk_size)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
                    total_bytes += len(chunk)

            if total_bytes == 0:
                raise ValueError("The uploaded file is empty.")

            os.replace(str(tmp_path), str(dest_path))
            tmp_path = None
            return total_bytes
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @app.route("/upload", methods=["GET", "POST"])
    @login_required
    def upload():
        if request.method == "POST":
            if "resume_file" not in request.files:
                flash("Please choose a PDF or DOCX resume file to upload.", "danger")
                return redirect(request.url)

            file = request.files["resume_file"]
            if not file or not file.filename or file.filename.strip() == "":
                flash("No file selected. Please upload a PDF or DOCX resume.", "danger")
                return redirect(request.url)

            original_name = secure_filename(file.filename)
            if not original_name or not allowed_file(original_name):
                flash("Invalid file format. Only .pdf and .docx resumes are permitted.", "danger")
                return redirect(request.url)

            ext = original_name.rsplit(".", 1)[1].lower()
            stored_name = f"{uuid.uuid4().hex}.{ext}"
            upload_path = Path(app.config["UPLOAD_FOLDER"]) / stored_name

            try:
                file_size = save_upload_streaming(
                    file,
                    upload_path,
                    expected_length=request.content_length,
                )

                analysis = analyze_resume_file(upload_path, ext, top_n_jobs=25)
                resume_id = persist_analysis_to_db(
                    user_id=session["user_id"],
                    original_filename=original_name,
                    stored_filename=stored_name,
                    file_type=ext,
                    file_size_bytes=file_size,
                    analysis=analysis,
                )
                extraction_method = analysis.get("parsed", {}).get("extraction_method", ext)
                if extraction_method == "ocr":
                    flash("Resume uploaded and analyzed successfully using OCR text extraction for this scanned PDF!", "success")
                elif extraction_method == "pdfplumber+ocr":
                    flash("Resume uploaded and analyzed successfully! (OCR fallback extracted text from scanned pages.)", "success")
                else:
                    flash("Resume uploaded and analyzed successfully!", "success")
                return redirect(url_for("analysis_results", resume_id=resume_id))
            except ValueError as exc:
                if upload_path.exists():
                    upload_path.unlink(missing_ok=True)
                flash(str(exc), "danger")
                return redirect(request.url)
            except MemoryError:
                logger.exception("Out of memory while processing uploaded resume: %s", original_name)
                if upload_path.exists():
                    upload_path.unlink(missing_ok=True)
                flash(
                    "The server ran out of memory while parsing this large resume. "
                    "Please try optimizing embedded images or uploading a text-based PDF/DOCX.",
                    "danger",
                )
                return redirect(request.url)
            except OSError as exc:
                logger.exception("Storage/IO error while saving resume %s: %s", original_name, exc)
                if upload_path.exists():
                    upload_path.unlink(missing_ok=True)
                if exc.errno == errno.ENOSPC:
                    msg = "Insufficient disk storage on the server to save this resume. Please free up space and try again."
                elif exc.errno == errno.EFBIG:
                    msg = "This file exceeds the operating system's maximum file size limit."
                elif exc.errno in (errno.EMFILE, errno.ENFILE):
                    msg = "The server is temporarily out of available file handles. Please try again shortly."
                elif isinstance(exc, PermissionError):
                    msg = "Server storage permissions prevented saving the uploaded resume."
                else:
                    msg = f"A file storage error occurred while saving the resume: {exc.strerror or exc}"
                flash(msg, "danger")
                return redirect(request.url)
            except pymysql.err.MySQLError as exc:
                logger.exception("Database error while storing analyzed resume %s: %s", original_name, exc)
                if upload_path.exists():
                    upload_path.unlink(missing_ok=True)
                err_code = exc.args[0] if exc.args else None
                if err_code in (1153, 2006):
                    msg = (
                        "The extracted resume text exceeded the MySQL server packet limit (max_allowed_packet). "
                        "Increase 'max_allowed_packet' in MySQL configuration (e.g., my.ini) and try again."
                    )
                elif err_code == 1406:
                    msg = "Some extracted resume metadata exceeded a database column size limit."
                else:
                    msg = "A database error occurred while saving the resume analysis. Please try again."
                flash(msg, "danger")
                return redirect(request.url)
            except Exception as exc:
                logger.exception("Error analyzing uploaded resume: %s", exc)
                if upload_path.exists():
                    upload_path.unlink(missing_ok=True)
                flash("An unexpected error occurred while processing the resume. Please try another file.", "danger")
                return redirect(request.url)

        clf_ready = get_classifier().is_ready
        return render_template("upload.html", clf_ready=clf_ready)

    @app.route("/analysis/<int:resume_id>")
    @login_required
    def analysis_results(resume_id: int):
        is_admin = session.get("user_role") == "admin"
        bundle = load_resume_bundle(resume_id, session["user_id"], is_admin=is_admin)
        if not bundle or not bundle["analysis"]:
            abort(404)

        gap = analyze_skill_gap(bundle["skills"], bundle["recommendations"])
        breakdown = bundle["analysis"]["score_breakdown"]
        chart_breakdown = {
            "labels": [v.get("label", k) for k, v in breakdown.items()],
            "scores": [float(v.get("score", 0)) for v in breakdown.values()],
            "maxes": [float(v.get("max", 0)) for v in breakdown.values()],
            "percentages": [
                round((float(v.get("score", 0)) / float(v.get("max", 1))) * 100, 1)
                if float(v.get("max", 0)) > 0 else 0
                for v in breakdown.values()
            ],
        }
        assistant_feedback = build_assistant_for_bundle(bundle)
        return render_template(
            "analysis.html",
            resume=bundle["resume"],
            analysis=bundle["analysis"],
            skills=bundle["skills"],
            skills_by_category=bundle["skills_by_category"],
            recommendations=bundle["recommendations"][:5],
            skill_gap=gap,
            chart_breakdown=chart_breakdown,
            assistant_feedback=assistant_feedback,
            saved_job_ids=bundle["saved_job_ids"],
            applied_jobs_map=bundle["applied_jobs_map"],
        )

    @app.route("/recommendations")
    @app.route("/recommendations/<int:resume_id>")
    @login_required
    def recommendations(resume_id: int | None = None):
        user_id = session["user_id"]
        is_admin = session.get("user_role") == "admin"

        user_resumes = query_all(
            "SELECT id, original_filename, uploaded_at FROM resumes WHERE user_id = %s ORDER BY uploaded_at DESC, id DESC",
            (user_id,),
        )
        if resume_id is None:
            if not user_resumes:
                return render_template(
                    "recommendations.html",
                    resume=None,
                    recommendations=[],
                    user_resumes=[],
                    categories=[],
                    locations=[],
                    job_types=[],
                    work_modes=[],
                    selected_category="",
                    selected_location="",
                    selected_job_type="",
                    selected_work_mode="",
                    selected_skill="",
                    sort_by="match_desc",
                    search_query="",
                    saved_job_ids=set(),
                    applied_jobs_map={},
                    total_unfiltered=0,
                )
            resume_id = int(user_resumes[0]["id"])

        bundle = load_resume_bundle(resume_id, user_id, is_admin=is_admin)
        if not bundle:
            abort(404)

        # Auto-refresh once if explicitly requested or if legacy records lack Explainable AI data
        should_refresh = request.args.get("refresh") == "1"
        if not should_refresh and bundle["recommendations"]:
            if not bundle["recommendations"][0].get("match_explanation"):
                should_refresh = True
        if not bundle["recommendations"]:
            should_refresh = True

        if should_refresh and bundle["resume"]["user_id"] == user_id:
            refresh_recommendations_for_resume(resume_id, user_id, top_n=25)
            bundle = load_resume_bundle(resume_id, user_id, is_admin=is_admin)

        all_recs = bundle["recommendations"]
        categories = sorted({r["category"] for r in all_recs if r.get("category")})
        locations = sorted({r["location"] for r in all_recs if r.get("location")})
        job_types = sorted({r["job_type"] for r in all_recs if r.get("job_type")})
        work_modes = sorted({r["work_mode"] for r in all_recs if r.get("work_mode")})

        selected_category = request.args.get("category", "").strip()
        selected_location = request.args.get("location", "").strip()
        selected_job_type = request.args.get("job_type", "").strip()
        selected_work_mode = request.args.get("work_mode", "").strip()
        selected_skill = request.args.get("skill", "").strip()
        sort_by = request.args.get("sort", "match_desc").strip()
        search_query = request.args.get("q", "").strip()

        filtered = list(all_recs)
        if selected_category:
            filtered = [r for r in filtered if r.get("category") == selected_category]
        if selected_location:
            filtered = [r for r in filtered if r.get("location") == selected_location]
        if selected_job_type:
            filtered = [r for r in filtered if r.get("job_type") == selected_job_type]
        if selected_work_mode:
            filtered = [r for r in filtered if r.get("work_mode") == selected_work_mode]
        if selected_skill:
            sk_low = selected_skill.lower()
            filtered = [
                r for r in filtered
                if sk_low in (r.get("required_skills") or "").lower()
                or any(sk_low in s.lower() for s in (r.get("matching_skills") or []))
                or any(sk_low in s.lower() for s in (r.get("missing_skills") or []))
            ]
        if search_query:
            sq = search_query.lower()
            filtered = [
                r for r in filtered
                if sq in r.get("title", "").lower()
                or sq in r.get("company", "").lower()
                or sq in r.get("required_skills", "").lower()
                or sq in r.get("description", "").lower()
            ]

        if sort_by == "match_asc":
            filtered.sort(key=lambda r: float(r.get("match_percentage") or 0.0))
        elif sort_by == "title_asc":
            filtered.sort(key=lambda r: (r.get("title") or "").lower())
        elif sort_by == "title_desc":
            filtered.sort(key=lambda r: (r.get("title") or "").lower(), reverse=True)
        else:
            sort_by = "match_desc"
            filtered.sort(key=lambda r: float(r.get("match_percentage") or 0.0), reverse=True)

        return render_template(
            "recommendations.html",
            resume=bundle["resume"],
            analysis=bundle["analysis"],
            recommendations=filtered,
            total_unfiltered=len(all_recs),
            user_resumes=user_resumes,
            categories=categories,
            locations=locations,
            job_types=job_types,
            work_modes=work_modes,
            selected_category=selected_category,
            selected_location=selected_location,
            selected_job_type=selected_job_type,
            selected_work_mode=selected_work_mode,
            selected_skill=selected_skill,
            sort_by=sort_by,
            search_query=search_query,
            saved_job_ids=bundle["saved_job_ids"],
            applied_jobs_map=bundle["applied_jobs_map"],
        )

    # ------------------------------------------------------------------
    # Saved Jobs (Bookmarks) & Application Activity Tracking
    # ------------------------------------------------------------------

    @app.route("/jobs/<int:job_id>/save", methods=["POST"])
    @login_required
    def save_job(job_id: int):
        user_id = session["user_id"]
        job = query_one("SELECT id, title FROM jobs WHERE id = %s AND is_active = 1", (job_id,))
        if not job:
            abort(404)
        resume_id = request.form.get("resume_id", type=int)
        if resume_id:
            owns_resume = query_one("SELECT id FROM resumes WHERE id = %s AND user_id = %s", (resume_id, user_id))
            if not owns_resume:
                resume_id = None
        execute(
            """
            INSERT INTO saved_jobs (user_id, job_id, resume_id)
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE resume_id = COALESCE(VALUES(resume_id), resume_id)
            """,
            (user_id, job_id, resume_id),
        )
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": True, "saved": True, "job_id": job_id})
        flash(f"Saved '{job['title']}' to your bookmarks.", "success")
        next_url = request.form.get("next", "")
        if next_url and next_url.startswith("/") and not next_url.startswith("//"):
            return redirect(next_url)
        return redirect(request.referrer or url_for("saved_jobs"))

    @app.route("/jobs/<int:job_id>/unsave", methods=["POST"])
    @login_required
    def unsave_job(job_id: int):
        user_id = session["user_id"]
        execute("DELETE FROM saved_jobs WHERE user_id = %s AND job_id = %s", (user_id, job_id))
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": True, "saved": False, "job_id": job_id})
        flash("Removed job from your saved bookmarks.", "info")
        next_url = request.form.get("next", "")
        if next_url and next_url.startswith("/") and not next_url.startswith("//"):
            return redirect(next_url)
        return redirect(request.referrer or url_for("saved_jobs"))

    @app.route("/saved-jobs")
    @login_required
    def saved_jobs():
        user_id = session["user_id"]
        rows = query_all(
            """
            SELECT sj.id AS saved_id, sj.job_id, sj.resume_id, sj.saved_at,
                   j.title, j.category, j.company, j.location, j.work_mode, j.job_type,
                   j.salary_range, j.experience_required, j.required_skills,
                   j.description, j.application_url, j.source,
                   jr.match_percentage, jr.matching_skills, jr.missing_skills
            FROM saved_jobs sj
            INNER JOIN jobs j ON j.id = sj.job_id
            LEFT JOIN job_recommendations jr
                ON jr.job_id = sj.job_id AND jr.resume_id = sj.resume_id
            WHERE sj.user_id = %s
            ORDER BY sj.saved_at DESC
            """,
            (user_id,),
        )
        app_rows = query_all(
            "SELECT id, job_id, status, application_type, applied_at FROM job_applications WHERE user_id = %s",
            (user_id,),
        )
        applied_jobs_map = {int(r["job_id"]): r for r in app_rows}
        for row in rows:
            row["matching_skills"] = parse_json_field(row.get("matching_skills"), [])
            row["missing_skills"] = parse_json_field(row.get("missing_skills"), [])
            url_ok, url_clean = validate_application_url(row.get("application_url"))
            row["has_valid_url"] = url_ok
            row["application_url"] = url_clean if url_ok else None
        return render_template("saved_jobs.html", saved_jobs=rows, applied_jobs_map=applied_jobs_map)

    @app.route("/jobs/<int:job_id>/apply-click", methods=["POST"])
    @login_required
    def apply_click(job_id: int):
        """Log an Apply Now click as 'Interested' (never auto-marked submitted) and redirect to verified URL."""
        user_id = session["user_id"]
        job = query_one(
            "SELECT id, title, company, application_url FROM jobs WHERE id = %s AND is_active = 1",
            (job_id,),
        )
        if not job:
            abort(404)

        url_ok, url_clean = validate_application_url(job.get("application_url"))
        if not url_ok:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"ok": False, "error": "Application link unavailable."}), 400
            flash("Application link unavailable for this role.", "warning")
            return redirect(request.referrer or url_for("recommendations"))

        user = get_current_user()
        applicant_name = (user or {}).get("full_name") or session.get("user_name") or "Candidate"
        applicant_email = (user or {}).get("email") or ""

        resume_id = request.form.get("resume_id", type=int)
        match_pct = None
        if resume_id:
            owns_resume = query_one("SELECT id FROM resumes WHERE id = %s AND user_id = %s", (resume_id, user_id))
            if not owns_resume:
                resume_id = None
            else:
                rec_row = query_one(
                    "SELECT match_percentage FROM job_recommendations WHERE resume_id = %s AND job_id = %s",
                    (resume_id, job_id),
                )
                if rec_row:
                    match_pct = rec_row["match_percentage"]

        # Record click as 'Interested' — never automatically mark as 'Applied' / submitted.
        # Do not overwrite status if the user already manually updated it.
        execute(
            """
            INSERT INTO job_applications
                (user_id, job_id, resume_id, applicant_name, applicant_email,
                 application_type, application_url, match_percentage, status, notes)
            VALUES (%s, %s, %s, %s, %s, 'apply_click', %s, %s, 'Interested',
                    'Opened official careers portal link (not automatically marked as submitted).')
            ON DUPLICATE KEY UPDATE
                application_url = VALUES(application_url),
                resume_id = COALESCE(VALUES(resume_id), resume_id),
                match_percentage = COALESCE(VALUES(match_percentage), match_percentage)
            """,
            (user_id, job_id, resume_id, applicant_name[:150], applicant_email[:180], url_clean, match_pct),
        )

        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": True, "url": url_clean, "status": "Interested"})
        return redirect(url_clean)

    @app.route("/applications")
    @login_required
    def applications():
        user_id = session["user_id"]
        status_filter = request.args.get("status", "").strip()
        if status_filter and status_filter in ALLOWED_APPLICATION_STATUSES:
            rows = query_all(
                """
                SELECT ja.id, ja.job_id, ja.resume_id, ja.application_type, ja.application_url,
                       ja.match_percentage, ja.status, ja.notes, ja.applied_at, ja.updated_at,
                       j.title, j.company, j.location, j.work_mode, j.job_type, j.category
                FROM job_applications ja
                INNER JOIN jobs j ON j.id = ja.job_id
                WHERE ja.user_id = %s AND ja.status = %s
                ORDER BY ja.updated_at DESC, ja.applied_at DESC
                """,
                (user_id, status_filter),
            )
        else:
            status_filter = ""
            rows = query_all(
                """
                SELECT ja.id, ja.job_id, ja.resume_id, ja.application_type, ja.application_url,
                       ja.match_percentage, ja.status, ja.notes, ja.applied_at, ja.updated_at,
                       j.title, j.company, j.location, j.work_mode, j.job_type, j.category
                FROM job_applications ja
                INNER JOIN jobs j ON j.id = ja.job_id
                WHERE ja.user_id = %s
                ORDER BY ja.updated_at DESC, ja.applied_at DESC
                """,
                (user_id,),
            )

        for row in rows:
            url_ok, url_clean = validate_application_url(row.get("application_url"))
            row["has_valid_url"] = url_ok
            row["application_url"] = url_clean if url_ok else None

        counts_rows = query_all(
            "SELECT status, COUNT(*) AS cnt FROM job_applications WHERE user_id = %s GROUP BY status",
            (user_id,),
        )
        status_counts = {r["status"]: int(r["cnt"]) for r in counts_rows}
        total_count = sum(status_counts.values())

        return render_template(
            "applications.html",
            applications=rows,
            allowed_statuses=ALLOWED_APPLICATION_STATUSES,
            status_filter=status_filter,
            status_counts=status_counts,
            total_count=total_count,
        )

    @app.route("/applications/<int:app_id>/status", methods=["POST"])
    @login_required
    def update_application_status(app_id: int):
        user_id = session["user_id"]
        record = query_one("SELECT id, job_id FROM job_applications WHERE id = %s AND user_id = %s", (app_id, user_id))
        if not record:
            abort(404)
        new_status = request.form.get("status", "").strip()
        notes = request.form.get("notes", "").strip()[:500]
        if new_status not in ALLOWED_APPLICATION_STATUSES:
            flash("Invalid application status selected.", "danger")
            return redirect(url_for("applications"))
        execute(
            "UPDATE job_applications SET status = %s, notes = %s WHERE id = %s AND user_id = %s",
            (new_status, notes or None, app_id, user_id),
        )
        flash(f"Application status updated to '{new_status}'.", "success")
        return redirect(url_for("applications"))

    @app.route("/applications/<int:app_id>/delete", methods=["POST"])
    @login_required
    def delete_application(app_id: int):
        user_id = session["user_id"]
        record = query_one("SELECT id FROM job_applications WHERE id = %s AND user_id = %s", (app_id, user_id))
        if not record:
            abort(404)
        execute("DELETE FROM job_applications WHERE id = %s AND user_id = %s", (app_id, user_id))
        flash("Application activity entry removed.", "info")
        return redirect(url_for("applications"))

    @app.route("/skill-gap")
    @app.route("/skill-gap/<int:resume_id>")
    @login_required
    def skill_gap(resume_id: int | None = None):
        user_id = session["user_id"]
        is_admin = session.get("user_role") == "admin"

        user_resumes = query_all(
            "SELECT id, original_filename, uploaded_at FROM resumes WHERE user_id = %s ORDER BY uploaded_at DESC, id DESC",
            (user_id,),
        )
        if resume_id is None:
            if not user_resumes:
                return render_template("skill_gap.html", resume=None, gap=None, user_resumes=[], recommendations=[], focus_job_id=None)
            resume_id = int(user_resumes[0]["id"])

        bundle = load_resume_bundle(resume_id, user_id, is_admin=is_admin)
        if not bundle:
            abort(404)

        focus_job_id = request.args.get("job_id", type=int)
        gap = analyze_skill_gap(bundle["skills"], bundle["recommendations"], focus_job_id=focus_job_id)

        return render_template(
            "skill_gap.html",
            resume=bundle["resume"],
            analysis=bundle["analysis"],
            gap=gap,
            user_resumes=user_resumes,
            recommendations=bundle["recommendations"],
            focus_job_id=focus_job_id,
        )

    @app.route("/history")
    @login_required
    def history():
        user_id = session["user_id"]
        rows = query_all(
            """
            SELECT r.id AS resume_id, r.original_filename, r.file_type, r.file_size_bytes,
                   r.uploaded_at, ra.overall_score, ra.predicted_category, ra.prediction_confidence,
                   (SELECT COUNT(*) FROM extracted_skills es WHERE es.resume_id = r.id) AS skills_count,
                   (SELECT MAX(jr.match_percentage) FROM job_recommendations jr WHERE jr.resume_id = r.id) AS top_match
            FROM resumes r
            LEFT JOIN resume_analysis ra ON ra.resume_id = r.id
            WHERE r.user_id = %s
            ORDER BY r.uploaded_at DESC, r.id DESC
            """,
            (user_id,),
        )
        return render_template("history.html", records=rows)

    @app.route("/resume/<int:resume_id>/delete", methods=["POST"])
    @login_required
    def delete_resume(resume_id: int):
        user_id = session["user_id"]
        is_admin = session.get("user_role") == "admin"
        if is_admin:
            row = query_one("SELECT id, stored_filename FROM resumes WHERE id = %s", (resume_id,))
        else:
            row = query_one(
                "SELECT id, stored_filename FROM resumes WHERE id = %s AND user_id = %s",
                (resume_id, user_id),
            )
        if not row:
            abort(404)

        disk_path = Path(app.config["UPLOAD_FOLDER"]) / row["stored_filename"]
        execute("DELETE FROM resumes WHERE id = %s", (resume_id,))
        if disk_path.exists():
            disk_path.unlink(missing_ok=True)
        flash("Resume and its analysis records were deleted.", "info")
        return redirect(url_for("admin_resumes" if request.args.get("from") == "admin" and is_admin else "history"))

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        user_id = session["user_id"]
        if request.method == "POST":
            action = request.form.get("action", "update_profile")
            if action == "change_password":
                current_pw = request.form.get("current_password", "")
                new_pw = request.form.get("new_password", "")
                confirm_pw = request.form.get("confirm_password", "")
                user = query_one("SELECT password_hash FROM users WHERE id = %s", (user_id,))
                if not user or not check_password_hash(user["password_hash"], current_pw):
                    flash("Current password is incorrect.", "danger")
                elif len(new_pw) < 8 or not re.search(r"[A-Za-z]", new_pw) or not re.search(r"\d", new_pw):
                    flash("New password must be 8+ characters with letters and numbers.", "danger")
                elif new_pw != confirm_pw:
                    flash("New password and confirmation do not match.", "danger")
                else:
                    execute(
                        "UPDATE users SET password_hash = %s WHERE id = %s",
                        (generate_password_hash(new_pw), user_id),
                    )
                    flash("Password updated successfully.", "success")
            else:
                full_name = request.form.get("full_name", "").strip()
                headline = request.form.get("headline", "").strip()[:180]
                location = request.form.get("location", "").strip()[:120]
                phone = request.form.get("phone", "").strip()[:40]
                if len(full_name) < 2:
                    flash("Full name must be at least 2 characters.", "danger")
                else:
                    execute(
                        "UPDATE users SET full_name = %s, headline = %s, location = %s, phone = %s WHERE id = %s",
                        (full_name, headline or None, location or None, phone or None, user_id),
                    )
                    session["user_name"] = full_name
                    flash("Profile updated successfully.", "success")
            return redirect(url_for("profile"))

        user = query_one(
            "SELECT id, full_name, email, role, headline, location, phone, created_at FROM users WHERE id = %s",
            (user_id,),
        )
        summary = query_one(
            """
            SELECT COUNT(*) AS total_resumes, COALESCE(MAX(overall_score), 0) AS best_score
            FROM resumes r
            LEFT JOIN resume_analysis ra ON ra.resume_id = r.id
            WHERE r.user_id = %s
            """,
            (user_id,),
        )
        return render_template("profile.html", user=user, summary=summary)

    # ------------------------------------------------------------------
    # Admin Panel Routes (Role-Based Access Control)
    # ------------------------------------------------------------------

    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        counts = {
            "users": int(query_one("SELECT COUNT(*) AS c FROM users")["c"]),
            "resumes": int(query_one("SELECT COUNT(*) AS c FROM resumes")["c"]),
            "jobs": int(query_one("SELECT COUNT(*) AS c FROM jobs WHERE is_active = 1")["c"]),
            "analyses": int(query_one("SELECT COUNT(*) AS c FROM resume_analysis")["c"]),
        }
        avg_row = query_one("SELECT COALESCE(AVG(overall_score), 0) AS avg_s FROM resume_analysis")
        counts["avg_score"] = round(float(avg_row["avg_s"]), 1) if avg_row else 0.0

        recent_resumes = query_all(
            """
            SELECT r.id, r.original_filename, r.file_type, r.uploaded_at,
                   u.full_name, u.email, ra.overall_score, ra.predicted_category
            FROM resumes r
            INNER JOIN users u ON u.id = r.user_id
            LEFT JOIN resume_analysis ra ON ra.resume_id = r.id
            ORDER BY r.uploaded_at DESC, r.id DESC
            LIMIT 8
            """
        )
        cat_rows = query_all(
            """
            SELECT predicted_category, COUNT(*) AS cnt
            FROM resume_analysis
            GROUP BY predicted_category
            ORDER BY cnt DESC
            LIMIT 8
            """
        )
        metrics = get_classifier().get_metrics()
        return render_template(
            "admin/dashboard.html",
            counts=counts,
            recent_resumes=recent_resumes,
            category_distribution=cat_rows,
            metrics=metrics,
        )

    @app.route("/admin/users")
    @admin_required
    def admin_users():
        users = query_all(
            """
            SELECT u.id, u.full_name, u.email, u.role, u.is_active, u.created_at,
                   COUNT(r.id) AS resume_count
            FROM users u
            LEFT JOIN resumes r ON r.user_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at DESC
            """
        )
        return render_template("admin/users.html", users=users)

    @app.route("/admin/users/<int:target_user_id>/toggle", methods=["POST"])
    @admin_required
    def admin_toggle_user(target_user_id: int):
        if target_user_id == session["user_id"]:
            flash("You cannot deactivate your own administrator account.", "warning")
            return redirect(url_for("admin_users"))
        target = query_one("SELECT id, is_active, full_name FROM users WHERE id = %s", (target_user_id,))
        if not target:
            abort(404)
        new_status = 0 if target["is_active"] else 1
        execute("UPDATE users SET is_active = %s WHERE id = %s", (new_status, target_user_id))
        state_lbl = "activated" if new_status else "deactivated"
        flash(f"User '{target['full_name']}' {state_lbl}.", "info")
        return redirect(url_for("admin_users"))

    @app.route("/admin/resumes")
    @admin_required
    def admin_resumes():
        records = query_all(
            """
            SELECT r.id AS resume_id, r.original_filename, r.file_type, r.file_size_bytes,
                   r.uploaded_at, u.full_name, u.email, ra.overall_score,
                   ra.predicted_category, ra.prediction_confidence
            FROM resumes r
            INNER JOIN users u ON u.id = r.user_id
            LEFT JOIN resume_analysis ra ON ra.resume_id = r.id
            ORDER BY r.uploaded_at DESC, r.id DESC
            LIMIT 100
            """
        )
        return render_template("admin/resumes.html", records=records)

    @app.route("/admin/jobs", methods=["GET", "POST"])
    @admin_required
    def admin_jobs():
        if request.method == "POST":
            title = request.form.get("title", "").strip()[:200]
            category = request.form.get("category", "Software Engineer").strip()[:120]
            company = request.form.get("company", "Not Specified").strip()[:200]
            location = request.form.get("location", "Not Specified").strip()[:150]
            work_mode = request.form.get("work_mode", "Not Specified").strip()
            if work_mode not in ALLOWED_WORK_MODES:
                work_mode = "Not Specified"
            job_type = request.form.get("job_type", "Not Specified").strip()[:60] or "Not Specified"
            salary_range = request.form.get("salary_range", "").strip()[:120] or None
            experience_required = request.form.get("experience_required", "Not Specified").strip()[:100]
            required_skills = request.form.get("required_skills", "").strip()
            description = request.form.get("description", "").strip()
            app_url_raw = request.form.get("application_url", "").strip()

            valid_url = True
            clean_url = None
            if app_url_raw:
                valid_url, clean_url = validate_application_url(app_url_raw)
                if not valid_url:
                    flash("Application URL must be a valid public http(s) URL (or leave blank).", "danger")

            if len(title) < 2 or len(description) < 20:
                flash("Job title and a meaningful description (20+ chars) are required.", "danger")
            elif valid_url:
                ext_id = f"admin_{uuid.uuid4().hex[:12]}"
                execute(
                    """
                    INSERT INTO jobs
                        (external_id, title, normalized_title, category, company, location,
                         work_mode, job_type, salary_range, experience_required,
                         required_skills, description, application_url, source, is_active)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'Admin Added Entry', 1)
                    """,
                    (
                        ext_id, title, title.lower()[:160], category, company,
                        location, work_mode, job_type, salary_range, experience_required,
                        required_skills, description, clean_url,
                    ),
                )
                flash(f"Added job entry '{title}'.", "success")
            return redirect(url_for("admin_jobs"))

        q = request.args.get("q", "").strip()
        if q:
            like = f"%{q}%"
            jobs = query_all(
                """
                SELECT id, title, category, company, location, work_mode, job_type,
                       salary_range, experience_required, required_skills, application_url,
                       source, is_active, created_at
                FROM jobs
                WHERE title LIKE %s OR company LIKE %s OR category LIKE %s OR required_skills LIKE %s
                ORDER BY id DESC
                LIMIT 100
                """,
                (like, like, like, like),
            )
        else:
            jobs = query_all(
                """
                SELECT id, title, category, company, location, work_mode, job_type,
                       salary_range, experience_required, required_skills, application_url,
                       source, is_active, created_at
                FROM jobs
                ORDER BY id DESC
                LIMIT 100
                """
            )
        total_jobs = int(query_one("SELECT COUNT(*) AS c FROM jobs")["c"])
        return render_template("admin/jobs.html", jobs=jobs, total_jobs=total_jobs, q=q)

    @app.route("/admin/jobs/<int:job_id>/delete", methods=["POST"])
    @admin_required
    def admin_delete_job(job_id: int):
        execute("DELETE FROM jobs WHERE id = %s", (job_id,))
        flash("Job entry deleted from database.", "info")
        return redirect(url_for("admin_jobs"))

    @app.route("/admin/datasets")
    @admin_required
    def admin_datasets():
        manifest = load_dataset_manifest()
        job_cats = query_all(
            "SELECT category, COUNT(*) AS cnt FROM jobs GROUP BY category ORDER BY cnt DESC"
        )
        return render_template("admin/datasets.html", manifest=manifest, job_cats=job_cats)

    @app.route("/admin/metrics")
    @admin_required
    def admin_metrics():
        metrics = get_classifier().get_metrics()
        return render_template("admin/metrics.html", metrics=metrics)

    # ------------------------------------------------------------------
    # Health Endpoint & Error Handlers
    # ------------------------------------------------------------------

    @app.route("/api/health")
    def api_health():
        db_ok, db_msg = check_connection()
        clf = get_classifier()
        return jsonify({
            "status": "ok" if (db_ok and clf.is_ready) else "degraded",
            "database": {"ok": db_ok, "message": db_msg},
            "classifier_ready": clf.is_ready,
        }), 200 if db_ok else 503

    @app.errorhandler(pymysql.MySQLError)
    def database_unavailable(exc):
        logger.exception("Database request failed")
        return render_template("error.html", code=503, message=(
            "Database unavailable. Start MySQL in XAMPP, check .env and run START.bat. "
            "See the server console for details.")), 503

    @app.errorhandler(CSRFError)
    def handle_csrf_error(exc):
        flash("Your form session expired. Please try again.", "warning")
        return redirect(request.referrer or url_for("index"))

    @app.errorhandler(413)
    def handle_file_too_large(_exc):
        flash(
            "The server or hosting proxy rejected this request because it exceeds its configured upload size limit. "
            "Check your reverse-proxy/hosting configuration (e.g., client_max_body_size in Nginx or LimitRequestBody in Apache).",
            "danger",
        )
        return redirect(url_for("upload"))

    @app.errorhandler(403)
    def handle_forbidden(_exc):
        return render_template("error.html", code=403, message="You do not have permission to access this page."), 403

    @app.errorhandler(404)
    def handle_not_found(_exc):
        return render_template("error.html", code=404, message="The requested page or resume analysis was not found."), 404

    @app.errorhandler(500)
    def handle_server_error(_exc):
        return render_template("error.html", code=500, message="An unexpected server error occurred. Please try again."), 500

    return app


app = create_app()

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    app.run(host=host, port=port, debug=Config.DEBUG)

"""Automated unit and integration tests for CareerAI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from docx import Document

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from config import Config, TestingConfig
from modules.job_recommender import load_jobs_from_csv, recommend_jobs
from modules.pipeline import analyze_resume_file
from modules.resume_classifier import ResumeClassifier
from modules.resume_parser import (
    extract_contact_info,
    parse_resume,
    split_into_sections,
    validate_file_signature,
)
from modules.resume_scorer import score_resume
from modules.skill_extractor import (
    extract_skills,
    group_skills_by_category,
    normalize_skill_name,
)
from modules.skill_gap import analyze_skill_gap
from modules.text_preprocessing import clean_raw_text, extract_keywords, normalize_for_ml

SAMPLE_RESUME_TEXT = """Aarav Sharma
aarav.sharma@example.com | +91 98765 43210 | github.com/aaravsharma | linkedin.com/in/aaravsharma

SUMMARY
Final-year B.Tech Computer Engineering student specializing in backend development, machine learning, and cloud deployment.

TECHNICAL SKILLS
Languages: Python, SQL, JavaScript, C++, Java
Frameworks & Libraries: Flask, FastAPI, Scikit-learn, Pandas, NumPy, React
Databases & Cloud: MySQL, PostgreSQL, Docker, AWS, Git, REST API

EXPERIENCE
Software Engineering Intern | TechNova Labs | 2025 - Present
- Developed Flask REST APIs serving 2,500+ users and reduced average response latency by 38%.
- Implemented automated CI/CD pipelines with Docker and GitHub Actions.
- Built machine learning classification pipelines achieving 86% F1-score.

PROJECTS
CareerAI Resume Analyzer
- Designed and deployed an NLP resume analysis system using Python, NLTK, TF-IDF, Scikit-learn, and MySQL.
- Built interactive dashboards with Chart.js and Bootstrap 5.

EDUCATION
B.Tech in Computer Engineering, Gujarat Technological University (2022 - 2026) | CGPA: 8.7/10

CERTIFICATIONS
AWS Certified Cloud Practitioner (2025)
Coursera Machine Learning Specialization
"""


def _make_sample_docx(path: Path, text: str = SAMPLE_RESUME_TEXT) -> Path:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.save(str(path))
    return path


def _make_minimal_pdf(path: Path, lines: list[str]) -> Path:
    """Create a valid minimal single-page text PDF using raw PDF 1.4 objects."""
    escaped_lines = []
    for ln in lines:
        safe = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        escaped_lines.append(f"({safe}) Tj T*")
    stream_body = "BT\n/F1 11 Tf\n50 760 Td\n14 TL\n" + "\n".join(escaped_lines) + "\nET"
    stream_bytes = stream_body.encode("latin-1", errors="ignore")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
        + stream_bytes
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(bytes(pdf))
    return path


# ------------------------------------------------------------------
# 1. Text Preprocessing
# ------------------------------------------------------------------


def test_text_preprocessing_preserves_tech_terms():
    cleaned = normalize_for_ml("Experienced with C++, Node.js, Scikit-learn, and CI/CD pipelines!")
    assert "c++" in cleaned
    assert "node.js" in cleaned
    assert "scikit-learn" in cleaned
    assert "ci/cd" in cleaned


def test_clean_raw_text_and_keywords():
    raw = "Python\u2022Flask\u2022MySQL\r\nPython Flask machine learning classification"
    cleaned = clean_raw_text(raw)
    assert "\x00" not in cleaned
    assert "\u2022" not in cleaned
    kws = extract_keywords(SAMPLE_RESUME_TEXT, top_n=10)
    assert len(kws) > 0
    assert all("term" in k and "count" in k for k in kws)


# ------------------------------------------------------------------
# 2. Resume Parser & Upload Signature Security
# ------------------------------------------------------------------


def test_validate_file_signature_rejects_fake_files(tmp_path: Path):
    fake_pdf = tmp_path / "malicious.pdf"
    fake_pdf.write_text("not really a pdf", encoding="utf-8")
    ok, _ = validate_file_signature(fake_pdf, "pdf")
    assert ok is False

    fake_docx = tmp_path / "fake.docx"
    fake_docx.write_bytes(b"MZfakeexecutable")
    ok, _ = validate_file_signature(fake_docx, "docx")
    assert ok is False


def test_parse_valid_docx_resume(tmp_path: Path):
    docx_path = _make_sample_docx(tmp_path / "resume.docx")
    ok, _ = validate_file_signature(docx_path, "docx")
    assert ok is True

    parsed = parse_resume(docx_path, "docx")
    assert parsed["candidate_name"] == "Aarav Sharma"
    assert parsed["candidate_email"] == "aarav.sharma@example.com"
    assert parsed["candidate_phone"] is not None
    assert "B.Tech" in parsed["education_summary"]
    assert "TechNova Labs" in parsed["experience_summary"]
    assert "CareerAI Resume Analyzer" in parsed["projects_summary"]


def test_parse_valid_pdf_resume(tmp_path: Path):
    pdf_path = _make_minimal_pdf(
        tmp_path / "resume.pdf",
        [line for line in SAMPLE_RESUME_TEXT.splitlines() if line.strip()],
    )
    ok, _ = validate_file_signature(pdf_path, "pdf")
    assert ok is True

    parsed = parse_resume(pdf_path, "pdf")
    assert parsed["candidate_email"] == "aarav.sharma@example.com"
    assert len(parsed["raw_text"]) > 100


def test_contact_and_section_extraction():
    contact = extract_contact_info(SAMPLE_RESUME_TEXT)
    assert contact["candidate_name"] == "Aarav Sharma"
    assert contact["candidate_email"] == "aarav.sharma@example.com"
    sections = split_into_sections(SAMPLE_RESUME_TEXT)
    assert sections["skills"]
    assert sections["education"]
    assert sections["certifications"]


# ------------------------------------------------------------------
# 3. Skill Extraction & Normalization
# ------------------------------------------------------------------


def test_skill_alias_normalization():
    assert normalize_skill_name("sklearn") == "scikit-learn"
    assert normalize_skill_name("NodeJS") == "node.js"
    assert normalize_skill_name("Postgres") == "postgresql"
    assert normalize_skill_name("k8s") == "kubernetes"


def test_extract_skills_from_sample_resume():
    sections = split_into_sections(SAMPLE_RESUME_TEXT)
    skills = extract_skills(SAMPLE_RESUME_TEXT, sections=sections)
    norms = {s["normalized_skill"] for s in skills}
    for expected in ("python", "flask", "mysql", "scikit-learn", "docker", "aws", "c++"):
        assert expected in norms, f"Expected skill '{expected}' missing from {norms}"

    grouped = group_skills_by_category(skills)
    assert len(grouped) >= 2


# ------------------------------------------------------------------
# 4. Transparent Scoring Engine
# ------------------------------------------------------------------


def test_scoring_weights_sum_to_100():
    assert sum(Config.SCORING_WEIGHTS.values()) == 100


def test_resume_scoring_deterministic_and_bounded(tmp_path: Path):
    docx_path = _make_sample_docx(tmp_path / "score_test.docx")
    parsed = parse_resume(docx_path, "docx")
    skills = extract_skills(parsed["raw_text"], sections=parsed["sections"])
    kws = extract_keywords(parsed["raw_text"])

    s1 = score_resume(parsed, skills, kws)
    s2 = score_resume(parsed, skills, kws)
    assert s1["overall_score"] == s2["overall_score"]
    assert 0 <= s1["overall_score"] <= 100
    assert s1["overall_score"] >= 60  # Strong sample resume should score well
    assert len(s1["strengths"]) >= 1
    assert isinstance(s1["weaknesses"], list)
    assert isinstance(s1["suggestions"], list)


# ------------------------------------------------------------------
# 5. Datasets, ML Classifier & Metrics
# ------------------------------------------------------------------


def test_datasets_exist_and_non_empty():
    for p in (Config.RESUME_DATASET_PATH, Config.JOBS_DATASET_PATH, Config.SKILLS_DATASET_PATH):
        assert Path(p).exists(), f"Dataset missing: {p}"
        assert Path(p).stat().st_size > 1000


def test_classifier_trained_and_metrics_valid():
    clf = ResumeClassifier()
    assert clf.is_ready, "ML classifier artifacts must be trained before running tests."

    metrics = clf.get_metrics()
    assert metrics["dataset_rows_used"] >= 1000
    assert 0.0 < metrics["accuracy"] <= 1.0
    assert 0.0 < metrics["f1_weighted"] <= 1.0
    assert len(metrics["model_comparison"]) >= 3

    pred = clf.predict(SAMPLE_RESUME_TEXT, top_k=3)
    assert pred["predicted_category"]
    assert 0.0 <= pred["confidence"] <= 100.0
    assert len(pred["top_categories"]) == 3


# ------------------------------------------------------------------
# 6. Job Recommendations & Skill Gap Analysis
# ------------------------------------------------------------------


def test_job_recommendation_and_skill_gap():
    jobs = load_jobs_from_csv()
    assert len(jobs) > 50

    sections = split_into_sections(SAMPLE_RESUME_TEXT)
    skills = extract_skills(SAMPLE_RESUME_TEXT, sections=sections)
    recs = recommend_jobs(SAMPLE_RESUME_TEXT, skills, jobs, top_n=8, predicted_category="Software Engineer")
    assert 5 <= len(recs) <= 8
    # Sorted descending by match_percentage
    scores = [r["match_percentage"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 100.0 for s in scores)

    gap_all = analyze_skill_gap(skills, recs)
    assert len(gap_all["existing_skills"]) > 0
    assert 0.0 <= gap_all["skill_match_percentage"] <= 100.0

    gap_focused = analyze_skill_gap(skills, recs, focus_job_id=recs[0]["job_id"])
    assert gap_focused["focus_job"]["job_id"] == recs[0]["job_id"]


def test_full_pipeline_on_docx(tmp_path: Path):
    docx_path = _make_sample_docx(tmp_path / "pipeline.docx")
    result = analyze_resume_file(docx_path, "docx", jobs_override=load_jobs_from_csv(), top_n_jobs=6)
    assert result["prediction"]["predicted_category"] != "Model Not Trained"
    assert len(result["recommendations"]) == 6
    assert 0 <= result["score"]["overall_score"] <= 100


# ------------------------------------------------------------------
# 7. Flask App Routes & Auth Protection
# ------------------------------------------------------------------


def test_flask_public_and_protected_routes():
    app = create_app(TestingConfig)
    client = app.test_client()

    # Public routes return 200
    assert client.get("/").status_code == 200
    assert client.get("/login").status_code == 200
    assert client.get("/register").status_code == 200

    # Protected routes redirect unauthenticated users to /login
    for protected in ("/dashboard", "/upload", "/recommendations", "/skill-gap", "/history", "/profile", "/admin", "/admin/metrics"):
        resp = client.get(protected, follow_redirects=False)
        assert resp.status_code == 302, f"Route {protected} did not redirect"
        assert "/login" in resp.headers["Location"]

    # Health endpoint returns JSON
    health = client.get("/api/health")
    assert health.status_code in (200, 503)
    data = json.loads(health.data)
    assert "database" in data
    assert data["classifier_ready"] is True


def test_demo_mode_displays_temporary_data_warning():
    app = create_app(TestingConfig)
    app.config["DEMO_MODE"] = True

    response = app.test_client().get("/")

    assert response.status_code == 200
    assert b"Do not upload sensitive documents" in response.data


# ------------------------------------------------------------------
# 8. Large / Unlimited Resume Uploads & Error Handling
# ------------------------------------------------------------------


def test_no_fixed_flask_max_content_length():
    app = create_app(TestingConfig)
    assert app.config["MAX_CONTENT_LENGTH"] is None


def test_large_multipage_pdf_over_30_pages_parses(tmp_path: Path):
    """Ensure the old 30-page PDF cap is gone and cache-flushing extraction works."""
    pages_count = 35
    objs: list[bytes] = []
    kids_refs = " ".join(f"{3 + i * 2} 0 R" for i in range(pages_count))
    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objs.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_refs}] /Count {pages_count} >>\nendobj\n".encode("latin-1"))

    font_id = 3 + pages_count * 2
    for i in range(pages_count):
        page_id = 3 + i * 2
        content_id = 4 + i * 2
        line = f"Page {i + 1}: Python Flask MySQL Scikit-learn AWS Docker Resume Aarav Sharma aarav@example.com"
        stream = f"BT\n/F1 11 Tf\n50 750 Td\n({line}) Tj\nET".encode("latin-1")
        objs.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>\nendobj\n".encode("latin-1")
        )
        objs.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        )
    objs.append(f"{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode("latin-1"))

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )

    pdf_path = tmp_path / "resume_35_pages.pdf"
    pdf_path.write_bytes(bytes(pdf))
    parsed = parse_resume(pdf_path, "pdf")
    assert "Page 1:" in parsed["raw_text"]
    assert "Page 35:" in parsed["raw_text"]


def test_large_pdf_and_docx_over_6mb_accepted(tmp_path: Path):
    """Verify PDF and DOCX files larger than the old 5 MB limit parse & analyze cleanly."""
    import zipfile

    # 1. Large (> 6 MB) valid PDF (trailing comment padding mimics large embedded payload)
    pdf_path = _make_minimal_pdf(
        tmp_path / "large_resume.pdf",
        [line for line in SAMPLE_RESUME_TEXT.splitlines() if line.strip()],
    )
    raw_pdf = pdf_path.read_bytes()
    large_pdf_clean = raw_pdf + (b"\n%" + b"A" * (6 * 1024 * 1024 + 4096))
    assert len(large_pdf_clean) > 6 * 1024 * 1024
    large_pdf_path = tmp_path / "large_6mb.pdf"
    large_pdf_path.write_bytes(large_pdf_clean)

    res_pdf = analyze_resume_file(large_pdf_path, "pdf", jobs_override=load_jobs_from_csv(), top_n_jobs=5)
    assert res_pdf["score"]["overall_score"] > 0
    assert len(res_pdf["recommendations"]) == 5

    # 2. Large (> 6 MB) valid DOCX (embedded media blob simulates high-res photo/graphics inside DOCX)
    docx_path = _make_sample_docx(tmp_path / "large_6mb.docx")
    with zipfile.ZipFile(docx_path, "a", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("word/media/large_avatar.bin", b"\x00" * (6 * 1024 * 1024 + 4096))
    assert docx_path.stat().st_size > 6 * 1024 * 1024

    res_docx = analyze_resume_file(docx_path, "docx", jobs_override=load_jobs_from_csv(), top_n_jobs=5)
    assert res_docx["score"]["overall_score"] >= 60
    assert len(res_docx["recommendations"]) == 5


def test_flask_large_upload_and_error_handling(tmp_path: Path, monkeypatch):
    """Test > 6 MB upload via Flask /upload route, invalid ext rejection, and ENOSPC/MemoryError cleanup."""
    import errno
    import io
    import shutil
    from database.db import execute, query_one

    app = create_app(TestingConfig)
    client = app.test_client()

    # Check upload page no longer shows a fixed 5 MB limit
    test_email = "upload_limit_test@careerai.local"
    execute("DELETE FROM users WHERE email = %s", (test_email,))
    client.post(
        "/register",
        data={
            "full_name": "Upload Tester",
            "email": test_email,
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    try:
        upload_page = client.get("/upload")
        assert upload_page.status_code == 200
        assert b"no fixed file size limit" in upload_page.data.lower()
        assert b"Maximum size:" not in upload_page.data

        # 1. Invalid extension still blocked
        bad_ext = client.post(
            "/upload",
            data={"resume_file": (io.BytesIO(b"hello world"), "notes.txt")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert b"Only .pdf and .docx" in bad_ext.data

        # 2. Spoofed PDF signature still blocked
        bad_sig = client.post(
            "/upload",
            data={"resume_file": (io.BytesIO(b"not a real pdf"), "fake.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert b"Invalid PDF file signature" in bad_sig.data

        # 3. Simulated ENOSPC (insufficient disk storage) handled cleanly
        def fake_disk_usage(_path):
            return shutil._ntuple_diskusage(1000, 1000, 0)

        monkeypatch.setattr(shutil, "disk_usage", fake_disk_usage)
        enospc_resp = client.post(
            "/upload",
            data={"resume_file": (io.BytesIO(b"%PDF-1.4 test"), "big.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert b"Insufficient disk storage" in enospc_resp.data
        monkeypatch.undo()

        # 4. Simulated MemoryError handled cleanly
        import app as app_mod

        def raise_mem(*_args, **_kwargs):
            raise MemoryError("simulated oom")

        monkeypatch.setattr(app_mod, "analyze_resume_file", raise_mem)
        pdf_path = _make_minimal_pdf(
            tmp_path / "mem.pdf",
            [line for line in SAMPLE_RESUME_TEXT.splitlines() if line.strip()],
        )
        with pdf_path.open("rb") as fh:
            mem_resp = client.post(
                "/upload",
                data={"resume_file": (fh, "mem.pdf")},
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        assert b"ran out of memory" in mem_resp.data
        monkeypatch.undo()

        # 5. Real > 6 MB PDF upload succeeds through Flask + MySQL persistence
        base_pdf = _make_minimal_pdf(
            tmp_path / "ok_big.pdf",
            [line for line in SAMPLE_RESUME_TEXT.splitlines() if line.strip()],
        )
        big_bytes = base_pdf.read_bytes() + (b"\n%" + b"P" * (6 * 1024 * 1024 + 8192))
        assert len(big_bytes) > 6 * 1024 * 1024
        ok_resp = client.post(
            "/upload",
            data={"resume_file": (io.BytesIO(big_bytes), "large_resume_7mb.pdf")},
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        assert ok_resp.status_code == 302
        assert "/analysis/" in ok_resp.headers["Location"]
        rid = int(ok_resp.headers["Location"].rstrip("/").split("/")[-1])

        row = query_one("SELECT stored_filename, file_size_bytes FROM resumes WHERE id = %s", (rid,))
        assert row is not None
        assert int(row["file_size_bytes"]) == len(big_bytes)
        (Path(app.config["UPLOAD_FOLDER"]) / row["stored_filename"]).unlink(missing_ok=True)
    finally:
        # Ensure no stray test user or .part files remain
        execute("DELETE FROM users WHERE email = %s", (test_email,))
        for leftover in Path(app.config["UPLOAD_FOLDER"]).glob(".upload_*.part"):
            leftover.unlink(missing_ok=True)


# ------------------------------------------------------------------
# 9. OCR Fallback for Scanned & Hybrid PDFs
# ------------------------------------------------------------------


def _make_scanned_pdf_from_text(path: Path, lines: list[str], blank: bool = False) -> Path:
    """Create a real image-only PDF (ZERO selectable text) by rasterizing text with Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1700, 2200), color="white")
    if not blank:
        draw = ImageDraw.Draw(img)
        font = None
        for font_path in (
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
        ):
            if Path(font_path).exists():
                font = ImageFont.truetype(font_path, 34)
                break
        if font is None:
            font = ImageFont.load_default()
        y = 70
        for line in lines:
            draw.text((80, y), line, fill="black", font=font)
            y += 52
    img.save(str(path), "PDF", resolution=200.0)
    return path


def _make_hybrid_pdf(path: Path, scanned_lines: list[str], text_lines: list[str]) -> Path:
    """Create a 2-page PDF: page 1 image-only (scanned), page 2 selectable digital text."""
    import io
    from PIL import Image, ImageDraw, ImageFont

    # Render page 1 as RGB JPEG image
    img = Image.new("RGB", (1200, 1550), color="white")
    draw = ImageDraw.Draw(img)
    font = None
    for font_path in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"):
        if Path(font_path).exists():
            font = ImageFont.truetype(font_path, 28)
            break
    if font is None:
        font = ImageFont.load_default()
    y = 60
    for line in scanned_lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 44
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    jpg_bytes = buf.getvalue()

    # Build page 2 text stream
    esc_lines = [
        f"({ln.replace(chr(92), chr(92)*2).replace('(', chr(92)+'(').replace(')', chr(92)+')')}) Tj T*"
        for ln in text_lines
    ]
    p2_stream = ("BT\n/F1 11 Tf\n50 760 Td\n14 TL\n" + "\n".join(esc_lines) + "\nET").encode("latin-1", errors="ignore")
    p1_stream = b"q\n612 0 0 792 0 0 cm\n/Im1 Do\nQ\n"

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /XObject << /Im1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(p1_stream)} >>\nstream\n".encode("latin-1") + p1_stream + b"\nendstream\nendobj\n",
        (
            f"5 0 obj\n<< /Type /XObject /Subtype /Image /Width 1200 /Height 1550 "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg_bytes)} >>\nstream\n"
        ).encode("latin-1") + jpg_bytes + b"\nendstream\nendobj\n",
        b"6 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 7 0 R /Resources << /Font << /F1 8 0 R >> >> >>\nendobj\n",
        f"7 0 obj\n<< /Length {len(p2_stream)} >>\nstream\n".encode("latin-1") + p2_stream + b"\nendstream\nendobj\n",
        b"8 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(bytes(pdf))
    return path


def test_text_based_pdf_skips_ocr(tmp_path: Path):
    pdf_path = _make_minimal_pdf(
        tmp_path / "digital.pdf",
        [line for line in SAMPLE_RESUME_TEXT.splitlines() if line.strip()],
    )
    parsed = parse_resume(pdf_path, "pdf")
    assert parsed["extraction_method"] == "pdfplumber"
    assert parsed["candidate_email"] == "aarav.sharma@example.com"


def test_scanned_image_pdf_uses_ocr_and_analyzes(tmp_path: Path):
    from modules.resume_parser import _is_ocr_available

    ocr_ok, backend = _is_ocr_available()
    assert ocr_ok, f"Expected Tesseract OCR or EasyOCR installed, got {backend}"

    scanned_pdf = _make_scanned_pdf_from_text(
        tmp_path / "scanned_resume.pdf",
        [line for line in SAMPLE_RESUME_TEXT.splitlines() if line.strip()],
    )
    # Confirm pdfplumber truly sees NO text inside the scanned PDF
    import pdfplumber
    with pdfplumber.open(str(scanned_pdf)) as pdf:
        assert (pdf.pages[0].extract_text() or "").strip() == ""

    result = analyze_resume_file(scanned_pdf, "pdf", jobs_override=load_jobs_from_csv(), top_n_jobs=5)
    parsed = result["parsed"]
    assert parsed["extraction_method"] == "ocr"
    assert "python" in {s["normalized_skill"] for s in result["skills"]}
    assert "flask" in {s["normalized_skill"] for s in result["skills"]}
    assert result["score"]["overall_score"] >= 50
    assert len(result["recommendations"]) == 5


def test_hybrid_pdf_merges_native_and_ocr(tmp_path: Path):
    from modules.resume_parser import _is_ocr_available

    ocr_ok, _ = _is_ocr_available()
    assert ocr_ok

    hybrid_pdf = _make_hybrid_pdf(
        tmp_path / "hybrid_resume.pdf",
        scanned_lines=[
            "Aarav Sharma",
            "aarav.sharma@example.com | +91 98765 43210",
            "TECHNICAL SKILLS",
            "Python, Flask, MySQL, Scikit-learn, Docker, AWS",
        ],
        text_lines=[
            "EDUCATION",
            "B.Tech Computer Engineering, Example University 2022 - 2026 CGPA 8.7/10",
            "PROJECTS",
            "Built CareerAI Resume Analyzer using NLP, TF-IDF, and Cosine Similarity.",
        ],
    )
    parsed = parse_resume(hybrid_pdf, "pdf")
    assert parsed["extraction_method"] == "pdfplumber+ocr"
    assert "python" in parsed["raw_text"].lower()
    assert "careerai" in parsed["raw_text"].lower()


def test_blank_scanned_pdf_raises_clear_error(tmp_path: Path):
    blank_pdf = _make_scanned_pdf_from_text(tmp_path / "blank.pdf", [], blank=True)
    with pytest.raises(ValueError) as exc_info:
        parse_resume(blank_pdf, "pdf")
    msg = str(exc_info.value).lower()
    assert "ocr" in msg
    assert "sufficient" in msg or "readable" in msg


# ------------------------------------------------------------------
# 10. Explainable AI Matching, URL Validation, Saved Jobs, Activity Tracking & Security
# ------------------------------------------------------------------


def test_validate_application_url_security():
    from modules.job_recommender import validate_application_url

    ok, clean = validate_application_url("https://www.ibm.com/careers")
    assert ok is True and clean == "https://www.ibm.com/careers"
    ok2, _ = validate_application_url("https://careers.google.com/jobs/results/")
    assert ok2 is True

    for bad in (
        "",
        None,
        "   ",
        "javascript:alert(1)",
        "data:text/html,<h1>hi</h1>",
        "ftp://example.com/jobs",
        "http://localhost:5000/fake",
        "http://127.0.0.1/apply",
        "https://not a valid url.com",
        "not-a-url",
        "https://company.example/apply",
    ):
        is_valid, _ = validate_application_url(bad)
        assert is_valid is False, f"Expected URL to be rejected: {bad!r}"


def test_jobs_csv_no_duplicates_and_required_roles():
    import pandas as pd

    df = pd.read_csv(Config.JOBS_DATASET_PATH).fillna("")
    assert df["external_id"].is_unique, "Duplicate external_id values found in jobs.csv"
    cats = set(df["category"].unique())
    for required_role in (
        "Python Developer",
        "Data Scientist",
        "Machine Learning Engineer",
        "AI Engineer",
        "Web Developer",
        "Cybersecurity Analyst",
    ):
        assert required_role in cats, f"Missing target role category: {required_role}"

    portal_rows = df[df["source"].str.contains("Sample Role Profile", na=False)]
    assert len(portal_rows) == 18
    from modules.job_recommender import validate_application_url
    for url in portal_rows["application_url"]:
        ok, _ = validate_application_url(url)
        assert ok is True, f"Portal reference URL failed validation: {url}"


def test_explainable_ai_recommendation_and_resume_assistant(tmp_path: Path):
    from modules.resume_scorer import build_resume_assistant_feedback

    docx_path = _make_sample_docx(tmp_path / "xai.docx")
    result = analyze_resume_file(docx_path, "docx", jobs_override=load_jobs_from_csv(), top_n_jobs=10)
    recs = result["recommendations"]
    assert len(recs) == 10
    for rec in recs:
        expl = rec.get("match_explanation") or {}
        assert expl.get("why_recommended")
        comps = expl.get("score_components") or {}
        assert set(comps.keys()) == {"tfidf_text", "skill_overlap", "title_category", "experience", "education"}
        total_comp = sum(float(v["score"]) for v in comps.values())
        assert abs(min(99.0, total_comp) - float(rec["match_percentage"])) <= 0.1

    # Missing skills have learning topics
    gap = result["skill_gap"]
    for lp in gap["learning_priorities"]:
        assert lp.get("topics_to_learn")

    # Resume Improvement Assistant returns grounded actionable items
    tips = build_resume_assistant_feedback(result["parsed"], result["score"], recs)
    assert len(tips) >= 1
    assert all(t.get("category") and t.get("action") for t in tips)


def test_full_career_platform_e2e_and_authorization(tmp_path: Path):
    from database.db import execute, query_one, query_all

    app = create_app(TestingConfig)
    client_a = app.test_client()
    client_b = app.test_client()

    email_a = "e2e_user_a@careerai.local"
    email_b = "e2e_user_b@careerai.local"
    execute("DELETE FROM users WHERE email IN (%s, %s)", (email_a, email_b))
    portal_job = query_one("SELECT id, title, application_url FROM jobs WHERE external_id = 'portal_ref_python_1'")
    no_url_job = query_one("SELECT id, title FROM jobs WHERE external_id = 'job_1'")
    assert portal_job is not None and no_url_job is not None

    try:
        # 1. Password confirmation mismatch rejected
        bad_reg = client_a.post(
            "/register",
            data={
                "full_name": "Alice Test",
                "email": email_a,
                "password": "Password123",
                "confirm_password": "Password456",
            },
        )
        assert b"Password and confirmation do not match." in bad_reg.data
        assert query_one("SELECT id FROM users WHERE email = %s", (email_a,)) is None

        # 2. Valid registration succeeds
        ok_reg = client_a.post(
            "/register",
            data={
                "full_name": "Alice Test",
                "email": email_a,
                "password": "Password123",
                "confirm_password": "Password123",
            },
            follow_redirects=False,
        )
        assert ok_reg.status_code == 302 and "/dashboard" in ok_reg.headers["Location"]

        # 3. Invalid login rejected
        client_b.post("/login", data={"email": email_a, "password": "WrongPassword99"})
        assert b"Please sign in" in client_b.get("/dashboard", follow_redirects=True).data

        # 4. Upload resume & auto-generate Explainable AI recommendations
        docx_path = _make_sample_docx(tmp_path / "alice_cv.docx")
        with docx_path.open("rb") as fh:
            up = client_a.post(
                "/upload",
                data={"resume_file": (fh, "alice_cv.docx")},
                content_type="multipart/form-data",
                follow_redirects=False,
            )
        assert up.status_code == 302 and "/analysis/" in up.headers["Location"]
        resume_id = int(up.headers["Location"].rstrip("/").split("/")[-1])

        analysis_html = client_a.get(f"/analysis/{resume_id}").get_data(as_text=True)
        assert "Resume Improvement Assistant" in analysis_html

        # 5. Recommendations page: heading, Explainable AI, Search/Filter/Sort, empty state
        rec_html = client_a.get(f"/recommendations/{resume_id}").get_data(as_text=True)
        assert "Recommended Jobs For You" in rec_html
        assert "Why this job is recommended" in rec_html

        empty_html = client_a.get(f"/recommendations/{resume_id}?q=zzzznonexistent999").get_data(as_text=True)
        assert "No Matching Jobs Found" in empty_html

        sorted_html = client_a.get(f"/recommendations/{resume_id}?sort=title_asc").get_data(as_text=True)
        assert "Recommended Jobs For You" in sorted_html

        # 6. Save job (and verify duplicate bookmark prevented)
        client_a.post(f"/jobs/{portal_job['id']}/save", data={"resume_id": resume_id})
        client_a.post(f"/jobs/{portal_job['id']}/save", data={"resume_id": resume_id})
        saved_rows = query_all(
            "SELECT id FROM saved_jobs WHERE user_id = (SELECT id FROM users WHERE email = %s) AND job_id = %s",
            (email_a, portal_job["id"]),
        )
        assert len(saved_rows) == 1
        assert portal_job["title"] in client_a.get("/saved-jobs").get_data(as_text=True)

        # 7. Apply Now on missing-URL job rejected safely
        bad_apply = client_a.post(
            f"/jobs/{no_url_job['id']}/apply-click",
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
        assert bad_apply.status_code == 400

        # 8. Apply Now on verified portal URL logs as 'Interested' (NOT auto-submitted!)
        ok_apply = client_a.post(
            f"/jobs/{portal_job['id']}/apply-click",
            data={"resume_id": resume_id},
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
        assert ok_apply.status_code == 200
        payload = ok_apply.get_json()
        assert payload["ok"] is True and payload["status"] == "Interested"
        assert payload["url"] == portal_job["application_url"]

        app_row = query_one(
            "SELECT id, status, application_type FROM job_applications WHERE user_id = (SELECT id FROM users WHERE email = %s) AND job_id = %s",
            (email_a, portal_job["id"]),
        )
        assert app_row["status"] == "Interested"
        assert app_row["application_type"] == "apply_click"

        # 9. Manual status update to 'Applied' -> 'Interview'
        upd = client_a.post(
            f"/applications/{app_row['id']}/status",
            data={"status": "Applied", "notes": "Submitted directly on official portal"},
            follow_redirects=True,
        )
        assert "Applied" in upd.get_data(as_text=True)
        assert query_one("SELECT status FROM job_applications WHERE id = %s", (app_row["id"],))["status"] == "Applied"

        # 10. Unauthorized cross-user access blocked
        client_b.post(
            "/register",
            data={
                "full_name": "Bob Other",
                "email": email_b,
                "password": "Password123",
                "confirm_password": "Password123",
            },
        )
        assert client_b.get(f"/analysis/{resume_id}").status_code == 404
        assert client_b.post(f"/applications/{app_row['id']}/status", data={"status": "Rejected"}).status_code == 404
        assert client_b.post(f"/applications/{app_row['id']}/delete").status_code == 404
        assert query_one("SELECT status FROM job_applications WHERE id = %s", (app_row["id"],))["status"] == "Applied"

        # 11. Logout & login persistence of saved jobs & activity
        client_a.post("/logout")
        relogin = client_a.post("/login", data={"email": email_a, "password": "Password123"}, follow_redirects=False)
        assert relogin.status_code == 302
        assert portal_job["title"] in client_a.get("/saved-jobs").get_data(as_text=True)
        assert portal_job["title"] in client_a.get("/applications").get_data(as_text=True)

        # 12. Unsave job
        client_a.post(f"/jobs/{portal_job['id']}/unsave")
        assert portal_job["title"] not in client_a.get("/saved-jobs").get_data(as_text=True)

        # Clean up uploaded file
        r_meta = query_one("SELECT stored_filename FROM resumes WHERE id = %s", (resume_id,))
        if r_meta:
            (Path(app.config["UPLOAD_FOLDER"]) / r_meta["stored_filename"]).unlink(missing_ok=True)
    finally:
        execute("DELETE FROM users WHERE email IN (%s, %s)", (email_a, email_b))


def test_empty_resume_rejected_cleanly(tmp_path: Path):
    empty_docx = tmp_path / "empty.docx"
    doc = Document()
    doc.save(str(empty_docx))
    with pytest.raises(ValueError):
        parse_resume(empty_docx, "docx")


def test_health_handles_db_failure(monkeypatch):
    import app as app_mod

    monkeypatch.setattr(app_mod, "check_connection", lambda: (False, "simulated db outage"))
    app = create_app(TestingConfig)
    resp = app.test_client().get("/api/health")
    assert resp.status_code == 503
    data = resp.get_json()
    assert data["database"]["ok"] is False
    assert data["status"] == "degraded"

See START_HERE.txt for Windows setup.

# CareerAI – AI-Powered Resume Analyzer & Intelligent Job Recommendation System

A complete, modular, production-style web application built as a **B.Tech Computer Engineering final-year project** using **Python, Flask, MySQL, Scikit-learn, NLTK, spaCy, Pandas, NumPy, Bootstrap 5, and Chart.js**.

CareerAI parses uploaded PDF and DOCX resumes, extracts contact details and technical skills via NLP, computes a transparent deterministic resume score out of 100, predicts career categories using real trained Scikit-learn classifiers, ranks relevant dataset job profiles using **TF-IDF + Cosine Similarity + Skill Overlap**, performs **Skill Gap Analysis**, and provides a role-based **Admin Panel** with dataset statistics and model evaluation metrics.

## Free Online Demo

The Render Blueprint in `render.yaml` can deploy a public demo with registration, login, resume analysis, and job recommendations. The free container runs the Flask app and MariaDB together; it may sleep when idle, and its temporary filesystem is cleared when it restarts or redeploys. This resets demo accounts, database records, and uploaded resumes. Do not upload sensitive resumes or use this free demo for production.

To deploy, connect this GitHub repository to Render and create a Blueprint from `render.yaml`. Render generates the app secret and initial admin password; view the generated `ADMIN_PASSWORD` in the service's environment settings if you need the demo admin account.

### Static showcase on Surge

`surge-showcase/` contains a static project overview only. It does not run Flask, login, database, resume upload, or analysis features. Surge URLs are public and are not password-protected; do not use a secret URL to protect private information.

After installing the Surge CLI and signing in to your Surge account, publish the folder with a unique domain:

```powershell
surge .\surge-showcase careerai-your-unique-name.surge.sh
```

For the working application, use the Render instructions above instead.

---

## Key Features

1. **Secure Authentication & RBAC:** Registration, login, password hashing (`werkzeug.security`), CSRF protection (`Flask-WTF`), HTTP-only session cookies, ownership-checked resume access, and dedicated Admin routes.
2. **Secure Resume Upload & Parsing with OCR Fallback:** Drag-and-drop PDF and DOCX uploads with **no fixed application file size limit** (`MAX_CONTENT_LENGTH = None`), **1 MB chunked streaming** to temp files, **magic-byte signature validation**, cache-flushed page-by-page extraction (`pdfplumber` and `python-docx`), and **automatic OCR fallback** (`pypdfium2` + **Tesseract OCR**, with optional EasyOCR secondary fallback) for scanned/image-based and hybrid PDFs.
3. **NLP Preprocessing & Skill Extraction:** Text cleaning, technical token protection (`C++`, `C#`, `Node.js`, `CI/CD`, `Scikit-learn`), NLTK stopword removal & WordNet lemmatization (with optional spaCy support), keyword/bigram extraction, and normalized skill taxonomy matching via `dataset/skills.csv` (492 skills).
4. **Transparent Resume Scoring (0–100):** Configurable weighted rubric across 7 criteria (`Config.SCORING_WEIGHTS`, sum = 100):
   - Technical Skills (30) · Work Experience (20) · Projects (15) · Education (10) · Certifications (10) · Keywords & ATS (10) · Contact & Formatting (5)
   - Generates grounded strengths, weaknesses, and actionable improvement suggestions.
5. **Real ML Career Classification:** Benchmarks **Linear SVM**, **Random Forest**, **Logistic Regression**, and **Multinomial Naive Bayes** on a **leak-free stratified 80/20 split** of 2,481 real resumes across 23 categories. Saves models via `joblib`.
6. **Explainable AI Job Recommendations:** Automatically computes and stores top **25** matches in MySQL using a transparent 5-signal formula: **TF-IDF Cosine Similarity (35%) + Skill Overlap (35%) + Title/Category Alignment (15%) + Experience Alignment (10%) + Education Alignment (5%)**, complete with per-component score breakdowns and plain-English explanations (`job_recommendations.match_explanation`).
7. **Job Discovery, Search, Filter & Sort:** Dedicated **"Recommended Jobs For You"** page with search (title, company, skills, description), filters (location, job type, required skill), sorting (match % or title), and clean empty states.
8. **Verified Official Apply Links & Application Activity Tracker:** Strict `validate_application_url()` checks allow only valid public `http(s)` URLs (showing *"Application link unavailable"* otherwise). Clicking **Apply Now** logs the role as **Interested** (`apply_click`) — never automatically marked as submitted — so users manually update status (`Interested`, `Applied`, `Under Review`, `Interview`, `Selected`, `Rejected`) with notes.
9. **Saved Jobs (Bookmarks):** Duplicate-safe MySQL bookmarks persisted per logged-in user across sessions.
10. **Skill Gap Analysis & Resume Improvement Assistant:** Aggregate and role-specific comparisons with **Suggested Topics to Learn**, plus a categorized **Resume Improvement Assistant** strictly grounded in actual uploaded resume sections and matched-job gaps (no fabricated claims).
11. **User Dashboard & History:** KPI overview (ATS Score, Predicted Career, Saved Jobs, Application Activity), score progression chart, top recommended jobs with Save/Apply Now, Skill Gap & Assistant previews, recent uploads, and safe deletion.
12. **Admin Panel:** User activation/deactivation, uploaded resume inspection, job dataset CRUD (with `work_mode`, `job_type`, `salary_range`, and validated `application_url`), dataset manifest & provenance view, and ML model evaluation report with Matplotlib plots.

---

## Datasets & Provenance

All raw and cleaned datasets live under `dataset/` and are documented in `dataset/dataset_manifest.json` with SHA-256 checksums:

| Dataset | File | Cleaned Rows | Source | License |
| --- | --- | ---: | --- | --- |
| **Resumes** | `dataset/resume_dataset.csv` | 2,481 (23 classes) | Kaggle / Hugging Face `snehaanbhawal/resume-dataset` (`opensporks/resumes`) | CC0-1.0 (Public Domain) |
| **Job Postings** | `dataset/jobs.csv` | 367 (13 categories) | 349 Hugging Face (`NxtGenIntern/...`, MIT) + 18 clearly labeled Sample Role Profiles linking to verified HTTP-200 official company career portals | MIT / Official Portal Links |
| **Skills Taxonomy** | `dataset/skills.csv` | 492 skills | Curated IT/CS taxonomy + merged external skills (228 merged) | MIT / Project Taxonomy |

> **Data Transparency Notice:** All 349 original Hugging Face job profiles honestly leave `application_url = NULL` (displaying *"Application link unavailable"*). The 18 added Sample Role Profiles (3 each for Python Developer, Data Scientist, Machine Learning Engineer, AI Engineer, Web Developer, and Cybersecurity Analyst) link solely to live HTTP-200 verified official company career portals with no fabricated salaries.

---

## Measured ML Model Evaluation Metrics

Trained using `scripts/train_model.py` on **2,481 labeled resumes** (23 classes) with a **strictly leak-free stratified 80/20 split** (1,984 train / 497 test). `TfidfVectorizer` (`max_features=12000`, `ngram_range=(1, 2)`, `sublinear_tf=True`) is fit **only on the training split**.

| Model | Accuracy | Precision (W) | Recall (W) | F1-Score (W) | F1-Score (Macro) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Linear SVM (Calibrated)** | **68.81%** | **70.48%** | **68.81%** | **68.31%** | **65.78%** | **Selected** |
| **Random Forest** | 68.41% | 71.02% | 68.41% | 66.35% | 62.27% | Benchmarked |
| **Logistic Regression** | 66.60% | 68.17% | 66.60% | 65.77% | 62.69% | Benchmarked |
| **Multinomial NB** | 51.11% | 60.09% | 51.11% | 47.13% | 42.78% | Benchmarked |

- Job corpus TF-IDF vectorizer: **5,307 terms** (`models/job_tfidf_vectorizer.pkl`)
- Confusion Matrix & Benchmark Plots: `static/images/confusion_matrix.png` and `static/images/model_comparison.png`
- Full per-class JSON metrics: `models/model_metrics.json`

*(Note: 68.81% accuracy across 23 noisy real-world resume classes far exceeds the 4.3% random baseline without any train/test leakage or duplicate overfitting.)*

---

## Project Architecture

```text
CareerAI/
├── app.py                       # Main Flask app (auth, upload, analysis, jobs, skill gap, admin)
├── config.py                    # Env-backed configuration, paths, security & scoring weights
├── requirements.txt             # Python dependencies
├── .env.example                 # Template environment variables
├── database/
│   ├── schema.sql               # MySQL schema (7 normalized tables with FKs & indexes)
│   └── db.py                    # Parameterized PyMySQL helper & connection manager
├── dataset/
│   ├── resume_dataset.csv       # Cleaned labeled resume dataset (2,481 rows)
│   ├── jobs.csv                 # Cleaned IT job postings dataset (349 rows)
│   ├── skills.csv               # Normalized skills taxonomy (492 rows)
│   ├── dataset_manifest.json    # Provenance, row counts, licenses & SHA-256 hashes
│   └── raw/                     # Original downloaded datasets
├── models/
│   ├── resume_classifier.pkl    # Best persisted Scikit-learn classifier (Linear SVM)
│   ├── tfidf_vectorizer.pkl     # Resume TF-IDF vectorizer (fit strictly on train split)
│   ├── job_tfidf_vectorizer.pkl # Job corpus TF-IDF vectorizer
│   └── model_metrics.json       # Real evaluation metrics & confusion matrix
├── modules/
│   ├── resume_parser.py         # PDF/DOCX extraction, magic-byte validation, sectioning
│   ├── text_preprocessing.py    # NLTK/spaCy cleaning, lemmatization & keyword extraction
│   ├── skill_extractor.py       # Taxonomy regex matching & canonical alias normalization
│   ├── resume_scorer.py         # Transparent 100-point rubric & grounded feedback engine
│   ├── resume_classifier.py     # Persisted ML classifier wrapper with probabilities
│   ├── job_recommender.py       # TF-IDF cosine similarity + skill overlap ranker
│   ├── skill_gap.py             # Existing vs missing skills & priority roadmap
│   └── pipeline.py              # End-to-end orchestrator + atomic MySQL persistence
├── scripts/
│   ├── prepare_dataset.py       # Dataset cleaning & manifest builder
│   ├── train_model.py           # Leak-free ML training, evaluation & plot generation
│   └── init_database.py         # Schema creation, admin seeding & CSV job import
├── static/
│   ├── css/style.css            # White / lavender / blue SaaS theme
│   ├── js/main.js               # Drag-and-drop upload, confirmations, UX enhancements
│   └── images/                  # Generated confusion_matrix.png & model_comparison.png
├── templates/                   # Responsive Jinja2 + Bootstrap 5 + Chart.js templates
│   └── admin/                   # Admin dashboard, users, resumes, jobs, datasets, metrics
├── tests/
│   └── test_careerai.py         # Automated pytest suite (15 tests)
└── uploads/                     # Runtime uploaded resumes (gitignored)
```

---

## Database Schema (MySQL)

9 normalized InnoDB tables (`utf8mb4_unicode_ci`) with foreign-key cascading deletes and parameterized queries:

- `users` — accounts, `scrypt` hashed passwords, role (`user` / `admin`), profile metadata
- `resumes` — file metadata, extracted raw/cleaned text, contact info, section summaries
- `resume_analysis` — overall ATS score, JSON breakdown, ML predicted category, confidence, strengths, weaknesses, suggestions, keywords
- `jobs` — 367 curated dataset + official portal reference + admin-managed entries (`work_mode`, `job_type`, `salary_range`, `application_url`)
- `extracted_skills` — normalized skills per resume with source section provenance
- `job_recommendations` — top 25 ranked matches storing match %, TF-IDF cosine, skill overlap, matching/missing skills, and `match_explanation` JSON
- `saved_jobs` — persistent duplicate-safe bookmarks (`UNIQUE (user_id, job_id)`)
- `job_applications` — external portal click log (`application_type='apply_click'`, default status `'Interested'`) and manual status tracking (`Interested`, `Applied`, `Under Review`, `Interview`, `Selected`, `Rejected`)
- `analysis_history` — audit trail for user dashboard progression tracking

To upgrade an existing 7-table database non-destructively and seed the 18 verified portal reference roles:
```powershell
python scripts/migrate_job_module.py
python scripts/seed_career_portals.py
```

---

## Project Deliverables & Documentation

- **Final PDF Report:** `docs/CareerAI_Final_Project_Report.pdf`
- **Application Screenshots:** `docs/screenshots/`
- **Automated Tests:** `tests/test_careerai.py` (**29 passing tests**)

---

## Local Setup & Running Instructions (Windows / XAMPP)

### 1. Start MySQL
Open **XAMPP Control Panel** and start **MySQL** (port `3306`).

### 2. Configure Environment
```powershell
cd CareerAI
Copy-Item .env.example .env
```
Edit `.env` if your MySQL user/password differs from XAMPP defaults (`root` / empty password), and set a strong `SECRET_KEY` and `ADMIN_PASSWORD`.

### 3. Activate Virtual Environment & Install Dependencies
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Optional for spaCy lemmatization: `python -m spacy download en_core_web_sm`. If unavailable, CareerAI automatically uses NLTK WordNet lemmatization.)*

*(For scanned/image-based PDF OCR fallback, install **Tesseract OCR** — on Windows: `winget install --id UB-Mannheim.TesseractOCR --exact`. CareerAI auto-detects Tesseract on `PATH` and standard install paths, or set `TESSERACT_CMD` in `.env`. `pypdfium2` handles PDF-to-image rendering directly, so Poppler is not required.)*

### 4. Train ML Models (Already Pre-Trained in `models/`)
To retrain and regenerate metrics and plots:
```powershell
python scripts/train_model.py
```

### 5. Initialize MySQL Database & Import Jobs Dataset
```powershell
python scripts/init_database.py
```
This creates `careerai_db`, applies `database/schema.sql`, seeds the admin user from `.env` (`ADMIN_EMAIL` / `ADMIN_PASSWORD`), and idempotently imports `dataset/jobs.csv` (349 roles).

### 6. Run the Application
```powershell
python app.py
```
Open **`http://127.0.0.1:5000`** in your browser.
Health check endpoint: **`http://127.0.0.1:5000/api/health`**

### 7. Local administrator
Use ADMIN_EMAIL (default admin@careerai.local). Leave ADMIN_PASSWORD blank to choose a password during initialization. Existing accounts retain their stored password. Run RESET_ADMIN.bat locally to change the configured active admin password.

## Running Automated Tests

```powershell
python -m pytest tests/test_careerai.py -v
```

Covers:
- Text preprocessing & protected technical tokens (`C++`, `Node.js`, `Scikit-learn`, `CI/CD`)
- Magic-byte file signature validation & PDF/DOCX parsing
- Contact & section extraction
- Skill normalization & alias mapping
- Deterministic 100-point resume scoring rubric
- Dataset presence & trained ML model predictions/metrics
- TF-IDF cosine similarity job ranking & skill gap analysis
- Flask public/protected route access control & `/api/health`

---

## Security Highlights

- **Password Hashing:** `werkzeug.security.generate_password_hash` / `check_password_hash`
- **SQL Injection Prevention:** 100% parameterized queries via PyMySQL
- **CSRF Protection:** Enabled globally via `Flask-WTF` (`CSRFProtect`)
- **Upload Validation:** Strict `.pdf`/`.docx` extension allow-list, no fixed app file size limit (`MAX_CONTENT_LENGTH = None`), 1 MB chunked streaming to disk, disk-space pre-check, UUID filenames, and binary magic-byte checks (ZIP `word/document.xml` validation for DOCX, `%PDF-` header check for PDF).
- **Large File Hosting Considerations:** When deploying behind a reverse proxy or updating MySQL, check external server limits:
  - **MariaDB / MySQL:** Local XAMPP default is `max_allowed_packet = 1M` (in `C:\xamppp\mysql\bin\my.ini`). Increase to e.g. `64M` if very large resumes contain >1 MB of extracted plain text.
  - **Nginx:** Set `client_max_body_size 0;` (unlimited) or your desired ceiling.
  - **Apache:** Set `LimitRequestBody 0` (unlimited) if hosting via `mod_wsgi`.
  - **Gunicorn / Reverse Proxies:** Increase request/worker timeouts (`--timeout 120`) for very large multi-hundred-page PDFs.
- **Session & Header Security:** `HttpOnly`, `SameSite=Lax`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy`
- **Access Control:** `@login_required`, `@admin_required`, and per-user ownership checks on resume reports and deletions

---

## Viva Preparation Talking Points

1. **Why avoid TF-IDF leakage?** Vectorizing before `train_test_split` leaks test vocabulary statistics into training and artificially inflates accuracy. CareerAI fits `TfidfVectorizer` strictly on `X_train`.
2. **Why compare 4 models instead of using only Random Forest?** Linear models (`LinearSVC`, `LogisticRegression`) often outperform tree ensembles on high-dimensional sparse TF-IDF text features (12,000 n-grams). Benchmarking empirically proves this on the held-out set (Linear SVM 68.81% vs Random Forest 68.41%).
3. **Why combine TF-IDF Cosine Similarity with Skill Overlap?** Pure TF-IDF captures overall domain terminology, while explicit normalized skill overlap prevents missing critical hard requirements (e.g., matching a Flask role without checking for Python/SQL).
4. **Why store both raw cosine similarity and blended match %?** For full explainability — candidates and evaluators can inspect the exact mathematical similarity alongside the human-friendly blended score.

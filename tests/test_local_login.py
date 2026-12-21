import sqlite3
import re
from types import SimpleNamespace

import app
from scripts import init_database as setup


def test_local_auth(monkeypatch):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE users(id INTEGER PRIMARY KEY, email UNIQUE, full_name,
               password_hash, role, headline, location, phone, created_at, is_active DEFAULT 1)""")

    def run(sql, args=()):
        return db.execute(sql.replace("%s", "?"), args)

    def one(sql, args=()):
        if "COUNT(" in sql:
            return dict(c=0, total_resumes=0, avg_score=0, avg_s=0)
        if "FROM users" in sql:
            row = run(sql, args).fetchone()
            return dict(row) if row else None

    for module in (app, setup):
        monkeypatch.setattr(module, "query_one", one)
        monkeypatch.setattr(module, "execute", lambda sql, args: run(sql, args).lastrowid)
    monkeypatch.setattr(app, "query_all", lambda *args: [])
    monkeypatch.setattr(app, "get_classifier", lambda: SimpleNamespace(get_metrics=lambda: {}))
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.org")
    monkeypatch.setenv("ADMIN_PASSWORD", "FirstPassword123")
    setup.seed_admin_user()
    monkeypatch.setattr(setup, "new_password", lambda: "SecondPassword123")
    setup.reset_admin()
    client = app.app.test_client()

    def submit(path, **data):
        html = client.get(path).text
        data["csrf_token"] = re.search('name="csrf_token" value="([^"]+)"', html)[1]
        return client.post(path, data=data, follow_redirects=True)

    email = "admin@example.org"
    assert "Invalid email" in submit("/login", email=email, password="FirstPassword123").text
    result = submit("/login", email=email, password="SecondPassword123")
    assert result.status_code == 200 and result.request.path == "/admin"
    client = app.app.test_client()
    fields = dict(email="test@example.org", password="Student123")
    result = submit("/register", full_name="Test Student", confirm_password="Student123", **fields)
    assert result.status_code == 200 and result.request.path == "/dashboard"
    client = app.app.test_client()
    result = submit("/login", **fields)
    assert result.status_code == 200 and result.request.path == "/dashboard"
    db.close()

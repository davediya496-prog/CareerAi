"""MySQL database helper module using parameterized queries via PyMySQL."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any, Generator, Iterable, Optional

import pymysql
from pymysql.cursors import DictCursor

from config import Config

logger = logging.getLogger(__name__)


def get_connection(include_database: bool = True) -> pymysql.connections.Connection:
    """Create and return a new MySQL connection configured from Config."""
    params: dict[str, Any] = {
        "host": Config.MYSQL_HOST,
        "port": Config.MYSQL_PORT,
        "user": Config.MYSQL_USER,
        "password": Config.MYSQL_PASSWORD,
        "charset": "utf8mb4",
        "cursorclass": DictCursor,
        "autocommit": False,
        "connect_timeout": 10,
    }
    if include_database:
        params["database"] = Config.MYSQL_DATABASE
    return pymysql.connect(**params)


@contextmanager
def db_cursor(
    commit: bool = False, include_database: bool = True
) -> Generator[DictCursor, None, None]:
    """Context manager yielding a DictCursor with automatic commit/rollback."""
    conn = get_connection(include_database=include_database)
    try:
        with conn.cursor() as cursor:
            yield cursor
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def query_one(sql: str, params: Optional[tuple | list] = None) -> Optional[dict[str, Any]]:
    """Execute a parameterized SELECT query and return a single row or None."""
    with db_cursor(commit=False) as cursor:
        cursor.execute(sql, params or ())
        return cursor.fetchone()


def query_all(sql: str, params: Optional[tuple | list] = None) -> list[dict[str, Any]]:
    """Execute a parameterized SELECT query and return all rows."""
    with db_cursor(commit=False) as cursor:
        cursor.execute(sql, params or ())
        return list(cursor.fetchall())


def execute(sql: str, params: Optional[tuple | list] = None) -> int:
    """Execute a parameterized INSERT/UPDATE/DELETE and return lastrowid."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(sql, params or ())
        return int(cursor.lastrowid)


def execute_many(sql: str, params_seq: Iterable[tuple | list]) -> int:
    """Execute a parameterized batch statement and return affected row count."""
    with db_cursor(commit=True) as cursor:
        count = cursor.executemany(sql, list(params_seq))
        return int(count)


def parse_json_field(value: Any, default: Any = None) -> Any:
    """Safely deserialize a MySQL JSON column that may arrive as str/bytes/native."""
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="ignore")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default
    return default


def check_connection() -> tuple[bool, str]:
    """Verify MySQL connectivity and return (ok, message)."""
    try:
        row = query_one("SELECT 1 AS ok, VERSION() AS version")
        if row:
            return True, f"Connected to MySQL {row['version']} ({Config.MYSQL_DATABASE})"
        return False, "Connected but health check returned empty result."
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return False, str(exc)

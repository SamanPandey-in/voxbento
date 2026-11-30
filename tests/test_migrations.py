"""Alembic migrations stay runnable on the SQLite versions users actually have."""

from __future__ import annotations

import importlib.util
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from types import ModuleType

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, event

VERSIONS_DIR = Path(__file__).resolve().parent.parent / "alembic" / "versions"


def test_booth_caption_counter_migration_preserves_history(tmp_path):
    """Existing booths start at zero; upgrading and rolling back preserve transcript relationships."""
    db_path = str(tmp_path / "booth-captions.db")
    migration = _load_migration("051_booth_caption_seq.py")
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE booths (id INTEGER PRIMARY KEY, language_code TEXT NOT NULL);
            CREATE TABLE transcript_segments (
                id INTEGER PRIMARY KEY, booth_id INTEGER REFERENCES booths(id) ON DELETE CASCADE, text TEXT
            );
            CREATE TABLE transcript_translations (
                id INTEGER PRIMARY KEY, segment_id INTEGER REFERENCES transcript_segments(id) ON DELETE CASCADE, text TEXT
            );
            INSERT INTO booths VALUES (1, 'de');
            INSERT INTO transcript_segments VALUES (1, 1, 'Guten Morgen');
            INSERT INTO transcript_translations VALUES (1, 1, 'Good morning');
        """)
    _run(db_path, migration.upgrade, foreign_keys=True)
    assert _columns(db_path, "booths")["caption_seq"][3] == 1
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT caption_seq FROM booths WHERE id = 1").fetchone() == (0,)
        conn.execute("INSERT INTO booths (id, language_code) VALUES (2, 'fr')")
        assert conn.execute("SELECT caption_seq FROM booths WHERE id = 2").fetchone() == (0,)
        conn.execute("UPDATE booths SET caption_seq = 42 WHERE id = 1")
    _run(db_path, migration.downgrade, foreign_keys=True)
    assert "caption_seq" not in _columns(db_path, "booths")
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT id, language_code FROM booths ORDER BY id").fetchall() == [(1, "de"), (2, "fr")]
        assert conn.execute("SELECT booth_id, text FROM transcript_segments").fetchall() == [(1, "Guten Morgen")]
        assert conn.execute("SELECT segment_id, text FROM transcript_translations").fetchall() == [(1, "Good morning")]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def _load_migration(filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location("migration_under_test", VERSIONS_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _columns(db_path: str, table: str) -> dict[str, sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    try:
        return {row[1]: row for row in conn.execute(f"PRAGMA table_info({table})")}
    finally:
        conn.close()


def _run(db_path: str, func, statements: list[str] | None = None, *, foreign_keys: bool = False) -> None:
    """Run a migration function and optionally record every SQL statement it emits."""
    engine = create_engine(f"sqlite:///{db_path}")
    if statements is not None:

        def _record(conn, cursor, statement, parameters, context, executemany):
            statements.append(statement)

        event.listen(engine, "before_cursor_execute", _record)
    try:
        with engine.connect() as sa_conn:
            if foreign_keys:
                sa_conn.exec_driver_sql("PRAGMA foreign_keys=ON")
            with Operations.context(MigrationContext.configure(sa_conn)):
                func()
            sa_conn.commit()
    finally:
        engine.dispose()


def _create_pre_018_users(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email VARCHAR(320) NOT NULL,
                display_name VARCHAR(200) NOT NULL,
                password_hash VARCHAR(200) NOT NULL,
                is_admin BOOLEAN NOT NULL DEFAULT 0,
                created_at DATETIME
            )
            """
        )
        conn.execute("CREATE UNIQUE INDEX ix_users_email ON users (email)")
        conn.execute("INSERT INTO users (email, display_name, password_hash) VALUES ('ada@example.org', 'Ada', 'hash')")
        conn.commit()
    finally:
        conn.close()


def test_migration_018_alters_password_hash_on_sqlite():
    """Migration 018 must not emit ALTER COLUMN (#671).

    ``op.alter_column`` renders ``ALTER TABLE ... ALTER COLUMN ... DROP NOT NULL``,
    which SQLite only understands from 3.53.0 onwards. Batch mode recreates the
    table instead, so the migration runs on any supported SQLite build. The
    statement assertion keeps this covered even when the test suite itself runs
    on a newer SQLite, where the plain ALTER would silently succeed.
    """
    migration = _load_migration("018_add_authtoken_and_user_email_verified.py")

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        _create_pre_018_users(db_path)

        statements: list[str] = []
        _run(db_path, migration.upgrade, statements)

        offenders = [s for s in statements if "ALTER COLUMN" in s.upper()]
        assert not offenders, f"upgrade must not ALTER COLUMN on SQLite: {offenders}"

        columns = _columns(db_path, "users")
        assert "email_verified" in columns
        assert columns["password_hash"][3] == 0, "password_hash should accept NULL after 018"

        conn = sqlite3.connect(db_path)
        try:
            # Batch mode recreates the table; the unique index and the row must survive.
            indexes = {row[1]: row[2] for row in conn.execute("PRAGMA index_list(users)")}
            assert indexes.get("ix_users_email") == 1, "email index must stay unique after the table recreate"
            assert [row[2] for row in conn.execute("PRAGMA index_info(ix_users_email)")] == ["email"]
            assert conn.execute("SELECT password_hash FROM users").fetchone() == ("hash",)
        finally:
            conn.close()

        _run(db_path, migration.downgrade)

        columns = _columns(db_path, "users")
        assert "email_verified" not in columns
        assert columns["password_hash"][3] == 1, "password_hash should be NOT NULL again after downgrade"
    finally:
        os.unlink(db_path)


def test_migration_018_downgrade_backfills_passwordless_accounts():
    """Downgrading 018 must not fail because an account has no password.

    Upgrading makes ``password_hash`` nullable, and passwordless accounts created
    afterwards keep NULL there. Rolling back restores NOT NULL, so the downgrade
    has to give those rows an unusable hash instead of aborting the migration.
    """
    migration = _load_migration("018_add_authtoken_and_user_email_verified.py")

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        _create_pre_018_users(db_path)
        _run(db_path, migration.upgrade)

        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "INSERT INTO users (email, display_name, password_hash) VALUES ('grace@example.org', 'Grace', NULL)"
            )
            conn.commit()
        finally:
            conn.close()

        _run(db_path, migration.downgrade)

        assert _columns(db_path, "users")["password_hash"][3] == 1
        conn = sqlite3.connect(db_path)
        try:
            hashes = dict(conn.execute("SELECT email, password_hash FROM users"))
        finally:
            conn.close()
        assert hashes["ada@example.org"] == "hash"
        assert hashes["grace@example.org"] == migration.UNUSABLE_PASSWORD_HASH
    finally:
        os.unlink(db_path)


def test_boolean_columns_use_portable_server_defaults() -> None:
    """PostgreSQL rejects integer defaults on boolean columns (#1248).

    SQLite accepts server_default="0"/"1", so only sa.true()/sa.false() keep the
    chain runnable on both databases.
    """
    integer_default = re.compile(r"""server_default=(?:sa\.text\(\s*)?["'][01]["']""")
    offenders = [
        f"{path.name}:{number}"
        for path in sorted(VERSIONS_DIR.glob("*.py"))
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if "sa.Boolean()" in line and integer_default.search(line)
    ]
    assert not offenders, f"use sa.true()/sa.false() for Boolean server_default: {offenders}"


def _create_010_transcript_segments(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE transcript_segments (
                id INTEGER PRIMARY KEY,
                room_id INTEGER NOT NULL,
                booth_id INTEGER,
                language_code VARCHAR(10) NOT NULL,
                text TEXT NOT NULL,
                created_at DATETIME NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _index_columns(db_path: str, table: str) -> dict[str, list[str]]:
    conn = sqlite3.connect(db_path)
    try:
        names = [row[1] for row in conn.execute(f"PRAGMA index_list({table})")]
        return {n: [r[2] for r in conn.execute(f"PRAGMA index_info({n})")] for n in names}
    finally:
        conn.close()


def test_050_indexes_transcript_segments_idempotently() -> None:
    migration = _load_migration("050_add_transcript_segment_indexes.py")
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "t.db")
        _create_010_transcript_segments(db_path)

        _run(db_path, migration.upgrade)
        _run(db_path, migration.upgrade)
        assert _index_columns(db_path, "transcript_segments") == {
            migration.ROOM_LANGUAGE_CREATED: ["room_id", "language_code", "created_at", "id"],
            migration.BOOTH_ID: ["booth_id"],
        }

        _run(db_path, migration.downgrade)
        _run(db_path, migration.downgrade)
        assert _index_columns(db_path, "transcript_segments") == {}

"""Serialized async SQLite 3 WAL engine with manual BEGIN IMMEDIATE and 60s backup."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = FULL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA temp_store = MEMORY")


class SqliteEngine:
    """Single-writer serialized async SQLite WAL engine (zero event-loop blocking)."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._lock = asyncio.Lock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        _apply_pragmas(self._conn)

    @property
    def db_path(self) -> str:
        return self._db_path

    async def migrate(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        def _apply() -> None:
            self._conn.executescript(sql)
            _apply_pragmas(self._conn)
        async with self._lock:
            await asyncio.to_thread(_apply)

    async def backup_to(self, dest_path: str | Path) -> Path:
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        def _do_backup() -> None:
            dst = sqlite3.connect(str(target))
            try:
                self._conn.backup(dst)
            finally:
                dst.close()
        async with self._lock:
            await asyncio.to_thread(_do_backup)
        return target

    async def run_write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        def _txn() -> T:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                result = fn(self._conn)
                self._conn.execute("COMMIT")
                return result
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

        async with self._lock:
            return await asyncio.to_thread(_txn)

    async def run_read(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        async with self._lock:
            return await asyncio.to_thread(fn, self._conn)

    async def close(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._conn.close)

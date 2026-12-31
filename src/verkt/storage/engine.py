"""Serialized async SQLite 3 WAL engine with manual BEGIN IMMEDIATE and 60s backup."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


_PRAGMAS = ("journal_mode=WAL", "synchronous=FULL", "foreign_keys=ON", "busy_timeout=5000", "temp_store=MEMORY")


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    for p in _PRAGMAS:
        conn.execute(f"PRAGMA {p}")


class SqliteEngine:
    """Single-writer serialized async SQLite WAL engine (zero event-loop blocking)."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path, self._lock = str(db_path), asyncio.Lock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        _apply_pragmas(self._conn)

    @property
    def db_path(self) -> str:
        return self._db_path

    async def migrate(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        async with self._lock:
            await asyncio.to_thread(lambda: (self._conn.executescript(sql), _apply_pragmas(self._conn)))

    async def backup_to(self, dest_path: str | Path) -> Path:
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        async with self._lock:
            await asyncio.to_thread(self._backup_sync, target)
        return target

    def _backup_sync(self, target: Path) -> None:
        with contextlib.closing(sqlite3.connect(str(target))) as dst:
            self._conn.backup(dst)

    async def run_write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        def _txn() -> T:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                res = fn(self._conn)
                self._conn.execute("COMMIT")
                return res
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

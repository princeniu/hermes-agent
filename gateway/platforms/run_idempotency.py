"""Durable, profile-scoped idempotency reservations for ``POST /v1/runs``.

The reservation is deliberately smaller than a durable run queue: it owns the
stable run identifier before execution is spawned, rejects key reuse with a
different request, and survives process restarts. A reservation left behind
by a crash is recoverable state, never permission to execute the request a
second time.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sqlite3
import time
import uuid

from hermes_state import apply_wal_with_fallback


MAX_IDEMPOTENCY_KEY_BYTES = 256


class InvalidRunIdempotencyKey(ValueError):
    """The supplied idempotency key cannot be used safely."""


class RunIdempotencyConflict(RuntimeError):
    """An existing key is bound to a different request fingerprint."""


@dataclass(frozen=True)
class RunReservation:
    run_id: str
    created: bool
    state: str
    created_at: float


class RunIdempotencyStore:
    """SQLite-backed atomic run-id reservation store.

    Rows are isolated by profile and API-key fingerprint. Only a SHA-256
    digest of the caller-provided idempotency key is persisted.
    """

    def __init__(
        self,
        *,
        home: Path,
        profile: str,
        api_key_fingerprint: str,
    ) -> None:
        if not profile or not api_key_fingerprint:
            raise ValueError("profile and API-key fingerprint are required")
        resolved_home = Path(home).expanduser().resolve()
        self.root = resolved_home / "api_runs"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        self.db_path = self.root / "idempotency.sqlite3"
        self.profile = profile
        self.api_key_fingerprint = api_key_fingerprint
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.db_path),
            timeout=5,
            isolation_level=None,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        apply_wal_with_fallback(
            connection,
            db_label="api_runs/idempotency.sqlite3",
        )
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA synchronous=FULL")
        for candidate in (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        ):
            if candidate.exists():
                os.chmod(candidate, 0o600)
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS run_idempotency (
                    profile TEXT NOT NULL,
                    api_key_fingerprint TEXT NOT NULL,
                    idempotency_key_fingerprint TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    run_id TEXT NOT NULL UNIQUE,
                    state TEXT NOT NULL CHECK(state IN ('reserved', 'accepted')),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (
                        profile,
                        api_key_fingerprint,
                        idempotency_key_fingerprint
                    )
                )
                """
            )

    @staticmethod
    def _key_fingerprint(key: str) -> str:
        if not isinstance(key, str):
            raise InvalidRunIdempotencyKey("Idempotency-Key must be a string")
        normalized = key.strip()
        byte_count = len(normalized.encode("utf-8"))
        if not normalized or byte_count > MAX_IDEMPOTENCY_KEY_BYTES:
            raise InvalidRunIdempotencyKey(
                f"Idempotency-Key must be 1-{MAX_IDEMPOTENCY_KEY_BYTES} UTF-8 bytes"
            )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def reserve(self, *, key: str, request_fingerprint: str) -> RunReservation:
        """Atomically create or replay a request reservation."""

        key_fingerprint = self._key_fingerprint(key)
        if not request_fingerprint:
            raise ValueError("request fingerprint is required")
        now = time.time()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    """
                    SELECT request_fingerprint, run_id, state, created_at
                    FROM run_idempotency
                    WHERE profile = ?
                      AND api_key_fingerprint = ?
                      AND idempotency_key_fingerprint = ?
                    """,
                    (self.profile, self.api_key_fingerprint, key_fingerprint),
                ).fetchone()
                if row is not None:
                    if row["request_fingerprint"] != request_fingerprint:
                        raise RunIdempotencyConflict(
                            "Idempotency-Key is already bound to another request"
                        )
                    connection.commit()
                    return RunReservation(
                        run_id=str(row["run_id"]),
                        created=False,
                        state=str(row["state"]),
                        created_at=float(row["created_at"]),
                    )

                run_id = f"run_{uuid.uuid4().hex}"
                connection.execute(
                    """
                    INSERT INTO run_idempotency (
                        profile,
                        api_key_fingerprint,
                        idempotency_key_fingerprint,
                        request_fingerprint,
                        run_id,
                        state,
                        created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'reserved', ?, ?)
                    """,
                    (
                        self.profile,
                        self.api_key_fingerprint,
                        key_fingerprint,
                        request_fingerprint,
                        run_id,
                        now,
                        now,
                    ),
                )
                connection.commit()
                return RunReservation(
                    run_id=run_id,
                    created=True,
                    state="reserved",
                    created_at=now,
                )
            except Exception:
                connection.rollback()
                raise

    def mark_accepted(self, *, key: str, run_id: str) -> None:
        """Record that the reserved run reached task registration."""

        key_fingerprint = self._key_fingerprint(key)
        now = time.time()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """
                    UPDATE run_idempotency
                    SET state = 'accepted', updated_at = ?
                    WHERE profile = ?
                      AND api_key_fingerprint = ?
                      AND idempotency_key_fingerprint = ?
                      AND run_id = ?
                    """,
                    (
                        now,
                        self.profile,
                        self.api_key_fingerprint,
                        key_fingerprint,
                        run_id,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("run idempotency reservation is missing")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

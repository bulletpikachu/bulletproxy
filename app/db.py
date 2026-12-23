from __future__ import annotations

import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from app.config import ApiKeyConfig, ModelPricingOverride, ReferencePricingConfig

DEFAULT_PRICING_KEY = "__default__"


class DuplicateKeyNameError(ValueError):
    """Raised when attempting to create a second API key for the same person."""


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    key TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL CHECK (role IN ('owner', 'friend')),
    created_at REAL NOT NULL,
    last_used_at REAL
);

CREATE TABLE IF NOT EXISTS request_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    key_id INTEGER,
    key_name TEXT NOT NULL,
    role TEXT NOT NULL,
    model TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    saved_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    ttft_ms REAL,
    stream INTEGER NOT NULL DEFAULT 0,
    error_detail TEXT
);

CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON request_logs(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_logs_key_name ON request_logs(key_name);
CREATE INDEX IF NOT EXISTS idx_logs_model ON request_logs(model);

CREATE TABLE IF NOT EXISTS model_pricing (
    model TEXT PRIMARY KEY,
    label TEXT NOT NULL DEFAULT '',
    input_cost_per_1m REAL NOT NULL DEFAULT 0.0,
    cached_input_cost_per_1m REAL,
    output_cost_per_1m REAL NOT NULL DEFAULT 0.0,
    updated_at REAL NOT NULL
);
"""


def generate_api_key(role: str) -> str:
    prefix = "sk-owner-" if role == "owner" else "sk-friend-"
    return f"{prefix}{secrets.token_urlsafe(24)}"


class UsageDB:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_locked()
            self._conn.commit()

    def _migrate_locked(self) -> None:
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(request_logs)").fetchall()
        }
        if "key_id" not in cols:
            self._conn.execute("ALTER TABLE request_logs ADD COLUMN key_id INTEGER")
        if "cached_tokens" not in cols:
            self._conn.execute(
                "ALTER TABLE request_logs ADD COLUMN cached_tokens INTEGER NOT NULL DEFAULT 0"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_logs_key_id ON request_logs(key_id)"
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- API Key Management (1 key per person via UNIQUE name COLLATE NOCASE) ---

    def seed_api_keys(self, keys: Iterable[ApiKeyConfig]) -> None:
        key_list = list(keys)
        if not key_list:
            return
        now = time.time()
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) AS c FROM api_keys").fetchone()["c"]
            owners = self._conn.execute(
                "SELECT COUNT(*) AS c FROM api_keys WHERE role = 'owner'"
            ).fetchone()["c"]

            if total == 0:
                to_seed = key_list
            elif owners == 0:
                to_seed = [k for k in key_list if k.role == "owner"]
            else:
                return

            for k in to_seed:
                try:
                    self._conn.execute(
                        """
                        INSERT INTO api_keys (name, key, role, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (k.name.strip(), k.key, k.role, now),
                    )
                except sqlite3.IntegrityError:
                    pass
            self._conn.commit()

    def get_api_key_by_secret(self, secret: str) -> dict[str, Any] | None:
        if not secret:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key = ?",
                (secret,),
            ).fetchone()
        return dict(row) if row else None

    def get_api_key_by_id(self, key_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE id = ?",
                (key_id,),
            ).fetchone()
        return dict(row) if row else None

    def count_owner_keys(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM api_keys WHERE role = 'owner'"
            ).fetchone()
        return int(row["c"]) if row else 0

    def touch_api_key(self, key_id: int, min_interval_s: float = 60.0) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE api_keys
                SET last_used_at = ?
                WHERE id = ? AND (last_used_at IS NULL OR last_used_at < ?)
                """,
                (now, key_id, now - min_interval_s),
            )
            self._conn.commit()

    def create_api_key(
        self,
        name: str,
        role: str = "friend",
        key: str | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Name is required.")
        if len(clean_name) > 80:
            raise ValueError("Name must be 80 characters or fewer.")
        if role not in ("owner", "friend"):
            raise ValueError("Role must be 'owner' or 'friend'.")

        secret = key or generate_api_key(role)
        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT id, name FROM api_keys WHERE name = ? COLLATE NOCASE",
                (clean_name,),
            ).fetchone()
            if existing is not None:
                raise DuplicateKeyNameError(
                    f"'{existing['name']}' already has an API key. "
                    "Each person is limited to 1 key — rotate or delete their existing key instead."
                )
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO api_keys (name, key, role, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (clean_name, secret, role, now),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise DuplicateKeyNameError(
                    f"Could not create key for '{clean_name}': {exc}"
                ) from exc

            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE id = ?",
                (int(cur.lastrowid),),
            ).fetchone()
        return dict(row)

    def rotate_api_key(self, key_id: int) -> dict[str, Any] | None:
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM api_keys WHERE id = ?",
                (key_id,),
            ).fetchone()
            if existing is None:
                return None
            new_secret = generate_api_key(existing["role"])
            self._conn.execute(
                "UPDATE api_keys SET key = ? WHERE id = ?",
                (new_secret, key_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE id = ?",
                (key_id,),
            ).fetchone()
        return dict(row)

    def delete_api_key(self, key_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM api_keys WHERE id = ?",
                (key_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def list_api_keys_with_stats(self, since_ts: float | None = None) -> list[dict[str, Any]]:
        join_filter = "AND r.timestamp >= ?" if since_ts is not None else ""
        params = (since_ts,) if since_ts is not None else ()
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    k.id,
                    k.name,
                    k.key,
                    k.role,
                    k.created_at,
                    k.last_used_at,
                    COUNT(r.id) AS requests,
                    COALESCE(SUM(CASE WHEN r.status_code >= 200 AND r.status_code < 300 THEN 1 ELSE 0 END), 0) AS ok_requests,
                    COALESCE(SUM(CASE WHEN r.status_code >= 400 THEN 1 ELSE 0 END), 0) AS error_requests,
                    COALESCE(SUM(r.prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(r.cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(r.completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(r.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(r.saved_usd), 0.0) AS saved_usd,
                    COALESCE(AVG(r.latency_ms), 0.0) AS avg_latency_ms,
                    MAX(r.timestamp) AS last_seen
                FROM api_keys k
                LEFT JOIN request_logs r
                    ON (r.key_id = k.id OR (r.key_id IS NULL AND LOWER(r.key_name) = LOWER(k.name)))
                    {join_filter}
                GROUP BY k.id
                ORDER BY
                    CASE WHEN k.role = 'owner' THEN 0 ELSE 1 END,
                    total_tokens DESC,
                    k.created_at ASC
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Model Pricing Management ---

    def seed_pricing(self, pricing: ReferencePricingConfig) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO model_pricing (
                    model, label, input_cost_per_1m, cached_input_cost_per_1m,
                    output_cost_per_1m, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    DEFAULT_PRICING_KEY,
                    pricing.reference_label,
                    float(pricing.default_input_cost_per_1m),
                    (
                        float(pricing.default_cached_input_cost_per_1m)
                        if pricing.default_cached_input_cost_per_1m is not None
                        else None
                    ),
                    float(pricing.default_output_cost_per_1m),
                    now,
                ),
            )
            for model_id, ov in pricing.model_overrides.items():
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO model_pricing (
                        model, label, input_cost_per_1m, cached_input_cost_per_1m,
                        output_cost_per_1m, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        ov.label,
                        float(ov.input_cost_per_1m),
                        (
                            float(ov.cached_input_cost_per_1m)
                            if ov.cached_input_cost_per_1m is not None
                            else None
                        ),
                        float(ov.output_cost_per_1m),
                        now,
                    ),
                )
            self._conn.commit()

    def get_pricing_config(self) -> ReferencePricingConfig:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM model_pricing ORDER BY model ASC"
            ).fetchall()

        ref_label = "Paid API Equivalent"
        default_in = 0.0
        default_cached: float | None = None
        default_out = 0.0
        overrides: dict[str, ModelPricingOverride] = {}

        for row in rows:
            if row["model"] == DEFAULT_PRICING_KEY:
                ref_label = row["label"] or "Paid API Equivalent"
                default_in = float(row["input_cost_per_1m"] or 0.0)
                default_cached = (
                    float(row["cached_input_cost_per_1m"])
                    if row["cached_input_cost_per_1m"] is not None
                    else None
                )
                default_out = float(row["output_cost_per_1m"] or 0.0)
            else:
                overrides[row["model"]] = ModelPricingOverride(
                    input_cost_per_1m=float(row["input_cost_per_1m"] or 0.0),
                    output_cost_per_1m=float(row["output_cost_per_1m"] or 0.0),
                    cached_input_cost_per_1m=(
                        float(row["cached_input_cost_per_1m"])
                        if row["cached_input_cost_per_1m"] is not None
                        else None
                    ),
                    label=row["label"] or "",
                )

        return ReferencePricingConfig(
            reference_label=ref_label,
            default_input_cost_per_1m=default_in,
            default_output_cost_per_1m=default_out,
            default_cached_input_cost_per_1m=default_cached,
            model_overrides=overrides,
        )

    def upsert_model_pricing(
        self,
        model: str,
        *,
        input_cost_per_1m: float,
        output_cost_per_1m: float,
        cached_input_cost_per_1m: float | None = None,
        label: str = "",
    ) -> None:
        clean_model = model.strip()
        if not clean_model:
            raise ValueError("Model name cannot be empty.")
        if input_cost_per_1m < 0 or output_cost_per_1m < 0:
            raise ValueError("Pricing rates must be >= 0.")
        if cached_input_cost_per_1m is not None and cached_input_cost_per_1m < 0:
            raise ValueError("Cached input rate must be >= 0.")

        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO model_pricing (
                    model, label, input_cost_per_1m, cached_input_cost_per_1m,
                    output_cost_per_1m, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model) DO UPDATE SET
                    label = excluded.label,
                    input_cost_per_1m = excluded.input_cost_per_1m,
                    cached_input_cost_per_1m = excluded.cached_input_cost_per_1m,
                    output_cost_per_1m = excluded.output_cost_per_1m,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_model,
                    label.strip(),
                    float(input_cost_per_1m),
                    float(cached_input_cost_per_1m) if cached_input_cost_per_1m is not None else None,
                    float(output_cost_per_1m),
                    now,
                ),
            )
            self._conn.commit()

    def delete_model_pricing(self, model: str) -> bool:
        if model == DEFAULT_PRICING_KEY:
            raise ValueError("Cannot delete default pricing.")
        with self._lock:
            cur = self._conn.execute("DELETE FROM model_pricing WHERE model = ?", (model,))
            self._conn.commit()
            return cur.rowcount > 0

    def list_logged_models(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT DISTINCT model
                FROM request_logs
                WHERE model IS NOT NULL AND model != '' AND model NOT LIKE 'models/%'
                ORDER BY model ASC
                """
            ).fetchall()
        return [str(r["model"]) for r in rows]

    def recalculate_saved_usd(
        self, pricing: ReferencePricingConfig, model: str | None = None
    ) -> int:
        where = "WHERE model = ?" if model else ""
        params = (model,) if model else ()
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, model, prompt_tokens, cached_tokens, completion_tokens
                FROM request_logs
                {where}
                """,
                params,
            ).fetchall()
            updates = [
                (
                    pricing.compute_saved_usd(
                        r["model"],
                        int(r["prompt_tokens"] or 0),
                        int(r["completion_tokens"] or 0),
                        int(r["cached_tokens"] or 0),
                    ),
                    int(r["id"]),
                )
                for r in rows
            ]
            if updates:
                self._conn.executemany(
                    "UPDATE request_logs SET saved_usd = ? WHERE id = ?",
                    updates,
                )
                self._conn.commit()
            return len(updates)

    # --- Request Logging & Analytics ---

    def log_request(
        self,
        *,
        key_name: str,
        role: str,
        model: str,
        endpoint: str,
        status_code: int,
        key_id: int | None = None,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        saved_usd: float = 0.0,
        latency_ms: float = 0.0,
        ttft_ms: float | None = None,
        stream: bool = False,
        error_detail: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        ts = timestamp if timestamp is not None else time.time()
        total = total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO request_logs (
                    timestamp, key_id, key_name, role, model, endpoint, status_code,
                    prompt_tokens, cached_tokens, completion_tokens, total_tokens, saved_usd,
                    latency_ms, ttft_ms, stream, error_detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    key_id,
                    key_name,
                    role,
                    model,
                    endpoint,
                    status_code,
                    int(prompt_tokens),
                    int(cached_tokens),
                    int(completion_tokens),
                    int(total),
                    float(saved_usd),
                    round(float(latency_ms), 2),
                    round(float(ttft_ms), 2) if ttft_ms is not None else None,
                    1 if stream else 0,
                    error_detail[:500] if error_detail else None,
                ),
            )
            if key_id is not None:
                self._conn.execute(
                    "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                    (ts, key_id),
                )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_summary(self, since_ts: float | None = None, *, hourly: bool = False) -> dict[str, Any]:
        where = "WHERE timestamp >= ?" if since_ts is not None else ""
        params = (since_ts,) if since_ts is not None else ()

        with self._lock:
            totals_row = self._conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_requests,
                    SUM(CASE WHEN status_code >= 200 AND status_code < 300 THEN 1 ELSE 0 END) AS ok_requests,
                    SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END) AS error_requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(saved_usd), 0.0) AS total_saved_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM request_logs
                {where}
                """,
                params,
            ).fetchone()

            by_user_rows = self._conn.execute(
                f"""
                SELECT
                    key_name,
                    role,
                    COUNT(*) AS requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(saved_usd), 0.0) AS saved_usd,
                    MAX(timestamp) AS last_seen
                FROM request_logs
                {where}
                GROUP BY key_name, role
                ORDER BY total_tokens DESC, requests DESC
                """,
                params,
            ).fetchall()

            by_model_rows = self._conn.execute(
                f"""
                SELECT
                    model,
                    COUNT(*) AS requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(saved_usd), 0.0) AS saved_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM request_logs
                {where}
                GROUP BY model
                ORDER BY requests DESC, total_tokens DESC
                """,
                params,
            ).fetchall()

            daily_rows = self._conn.execute(
                f"""
                SELECT
                    strftime('%Y-%m-%d', timestamp, 'unixepoch') AS day,
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(saved_usd), 0.0) AS saved_usd
                FROM request_logs
                {where}
                GROUP BY day
                ORDER BY day ASC
                """,
                params,
            ).fetchall()

            interval = 3600 if hourly else 86400
            activity = self._conn.execute(
                f"""
                SELECT CAST(timestamp / ? AS INTEGER) AS bucket, key_name,
                       COUNT(*) AS requests, SUM(prompt_tokens) AS prompt_tokens,
                       SUM(completion_tokens) AS completion_tokens,
                       SUM(total_tokens) AS total_tokens, SUM(cached_tokens) AS cached_tokens,
                       SUM(saved_usd) AS saved_usd
                FROM request_logs
                {where}
                GROUP BY bucket, key_name
                ORDER BY bucket
                """,
                (interval, *params),
            ).fetchall()

        return {
            "totals": dict(totals_row) if totals_row else {},
            "by_user": [dict(r) for r in by_user_rows],
            "by_model": [dict(r) for r in by_model_rows],
            "daily": [dict(r) for r in daily_rows],
            "activity": [dict(r) for r in activity],
            "interval": interval,
            "since": since_ts,
            "as_of": time.time(),
        }

    def get_logs(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        key_name: str | None = None,
        model: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if key_name:
            clauses.append("key_name = ?")
            params.append(key_name)
        if model:
            clauses.append("model = ?")
            params.append(model)
        if status == "ok":
            clauses.append("status_code >= 200 AND status_code < 300")
        elif status == "error":
            clauses.append("status_code >= 400")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock:
            total = self._conn.execute(
                f"SELECT COUNT(*) AS c FROM request_logs {where}",
                params,
            ).fetchone()["c"]

            rows = self._conn.execute(
                f"""
                SELECT *
                FROM request_logs
                {where}
                ORDER BY timestamp DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        return {
            "total": int(total),
            "logs": [dict(r) for r in rows],
        }

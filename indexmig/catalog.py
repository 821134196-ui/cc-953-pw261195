"""SQLite-backed catalog: the only durable state the migrator has.

The tables mirror the problem directly.

``records``
    The logical truth. It is addressed by the **old** key; a migration never
    renames or deletes a record to make the new rule fit.
``writes``
    The write-ahead trail: every accepted logical write, in acceptance order,
    with the bundle it has already been reflected in. ``version`` equals the
    write's own sequence number, so "is this staged row current?" is one integer
    comparison everywhere, including after a crash.
``bundles`` / ``stage``
    A bundle is one attempt to produce new-rule rows: a ``copy`` (freeze path)
    or a ``pointwise`` queue (live path). ``stage`` rows carry the version they
    were derived from, so a stale scan can never overwrite a newer write.
``idx``
    The materialised index per generation. Generations coexist, reads pin one,
    and rollback is a pin flip.
``resolutions``
    Explicit collision decisions together with the exact versions they were
    made against, so a later write can void a decision instead of silently
    applying it to data it never saw.

The catalog interprets no ordering rules; the engine passes derived values in.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    old_key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS writes (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    old_key      TEXT NOT NULL,
    op           TEXT NOT NULL CHECK (op IN ('put', 'delete')),
    payload      TEXT,
    version      INTEGER NOT NULL,
    reflected_in INTEGER
);
CREATE INDEX IF NOT EXISTS writes_unreflected ON writes (reflected_in, seq);

CREATE TABLE IF NOT EXISTS bundles (
    id     INTEGER PRIMARY KEY,
    kind   TEXT NOT NULL CHECK (kind IN ('copy', 'pointwise')),
    rule   TEXT NOT NULL,
    mark   INTEGER NOT NULL,
    cursor TEXT,
    ready  INTEGER NOT NULL DEFAULT 0,
    note   TEXT
);

CREATE TABLE IF NOT EXISTS stage (
    bundle  INTEGER NOT NULL,
    new_key TEXT NOT NULL,
    old_key TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (bundle, new_key, old_key)
);
CREATE INDEX IF NOT EXISTS stage_by_key ON stage (bundle, new_key);

CREATE TABLE IF NOT EXISTS idx (
    generation INTEGER NOT NULL,
    new_key    TEXT NOT NULL,
    old_key    TEXT NOT NULL,
    payload    TEXT NOT NULL,
    version    INTEGER NOT NULL,
    PRIMARY KEY (generation, new_key, old_key)
);
CREATE INDEX IF NOT EXISTS idx_by_old ON idx (generation, old_key);

CREATE TABLE IF NOT EXISTS resolutions (
    new_key  TEXT PRIMARY KEY,
    kept     TEXT,
    mode     TEXT NOT NULL CHECK (mode IN ('keep_one', 'keep_all')),
    snapshot TEXT NOT NULL,
    reason   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    name  TEXT PRIMARY KEY,
    value TEXT
);
"""


@dataclass(frozen=True)
class StagedRow:
    bundle: int
    new_key: str
    old_key: str
    version: int
    payload: dict


@dataclass(frozen=True)
class WriteEntry:
    seq: int
    old_key: str
    op: str
    payload: dict | None
    version: int
    reflected_in: int | None


@dataclass(frozen=True)
class Bundle:
    id: int
    kind: str
    rule: str
    mark: int
    cursor: str | None
    ready: bool
    note: str | None


class Catalog:
    """Durable store. Mutating methods are serialised by ``_lock``.

    The engine adds its own writer lock. This lock exists so SQLite is never
    entered concurrently from two threads and so read-modify-write sequences
    (assign a version, claim a write row) are atomic.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.path, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    @staticmethod
    def _encode(payload: dict | None) -> str | None:
        return None if payload is None else json.dumps(payload, sort_keys=True)

    @staticmethod
    def _write_entry(r: sqlite3.Row) -> WriteEntry:
        return WriteEntry(
            seq=r["seq"],
            old_key=r["old_key"],
            op=r["op"],
            payload=json.loads(r["payload"]) if r["payload"] is not None else None,
            version=r["version"],
            reflected_in=r["reflected_in"],
        )

    # -- meta --------------------------------------------------------------
    def get_meta(self, name: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE name = ?", (name,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, name: str, value: str | int | None) -> None:
        self.set_meta_many([(name, value)])

    def set_meta_many(self, items: Iterable[tuple[str, str | int | None]]) -> None:
        with self._tx() as c:
            for name, value in items:
                if value is None:
                    c.execute("DELETE FROM meta WHERE name = ?", (name,))
                else:
                    c.execute(
                        "INSERT INTO meta(name, value) VALUES (?, ?) "
                        "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                        (name, str(value)),
                    )

    # -- records + trail ---------------------------------------------------
    def commit_write(
        self, old_key: str, op: str, payload: dict | None, *, reflected_in: int | None
    ) -> WriteEntry:
        """Append to the trail and apply to ``records`` atomically."""
        encoded = self._encode(payload)
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO writes(old_key, op, payload, version, reflected_in) "
                "VALUES (?, ?, ?, 0, ?)",
                (old_key, op, encoded, reflected_in),
            )
            seq = int(cur.lastrowid)
            c.execute("UPDATE writes SET version = ? WHERE seq = ?", (seq, seq))
            if op == "put":
                c.execute(
                    "INSERT INTO records(old_key, payload, version) VALUES (?, ?, ?) "
                    "ON CONFLICT(old_key) DO UPDATE SET payload = excluded.payload, "
                    "version = excluded.version",
                    (old_key, encoded, seq),
                )
            else:
                c.execute("DELETE FROM records WHERE old_key = ?", (old_key,))
        return WriteEntry(seq, old_key, op, payload, seq, reflected_in)

    def get_record(self, old_key: str) -> tuple[dict, int] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload, version FROM records WHERE old_key = ?", (old_key,)
            ).fetchone()
        return (json.loads(row["payload"]), row["version"]) if row else None

    def records_after(self, cursor: str | None, limit: int) -> list[tuple[str, dict, int]]:
        with self._lock:
            if cursor is None:
                rows = self._conn.execute(
                    "SELECT old_key, payload, version FROM records ORDER BY old_key LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT old_key, payload, version FROM records WHERE old_key > ? "
                    "ORDER BY old_key LIMIT ?",
                    (cursor, limit),
                ).fetchall()
        return [(r["old_key"], json.loads(r["payload"]), r["version"]) for r in rows]

    def iter_records(self) -> list[tuple[str, dict, int]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT old_key, payload, version FROM records ORDER BY old_key"
            ).fetchall()
        return [(r["old_key"], json.loads(r["payload"]), r["version"]) for r in rows]

    def count_records(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) n FROM records").fetchone()["n"])

    # -- trail reads -------------------------------------------------------
    def latest_seq(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT MAX(seq) s FROM writes").fetchone()
        return int(row["s"] or 0)

    def unreflected(self, *, above: int = 0, through: int | None = None) -> list[WriteEntry]:
        """Newest unclaimed write per key with ``above < seq <= through``.

        Intermediate versions of one key cannot change the final merge, so only
        the newest matters; collapsing them keeps delta application O(distinct
        keys). ``through`` is the switch mark, which makes the delta immutable
        even if the trail grows later.
        """
        clauses = ["w.reflected_in IS NULL", "w.seq > ?"]
        args: list[Any] = [above]
        if through is not None:
            clauses.append("w.seq <= ?")
            args.append(through)
        sql = (
            "SELECT w.seq, w.old_key, w.op, w.payload, w.version, w.reflected_in "
            "FROM writes w JOIN ("
            "  SELECT MAX(seq) seq FROM writes w2 WHERE "
            + " AND ".join(c.replace("w.", "w2.") for c in clauses)
            + " GROUP BY w2.old_key"
            ") last ON last.seq = w.seq ORDER BY w.seq"
        )
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [self._write_entry(r) for r in rows]

    def claim_through(self, bundle: int, seq: int) -> int:
        """Claim unclaimed rows up to ``seq``; return the true count.

        ``AND reflected_in IS NULL`` is the guard: a row already consumed by
        another actor is never stolen, and the caller learns how many it owns
        instead of assuming the whole slice.
        """
        with self._tx() as c:
            cur = c.execute(
                "UPDATE writes SET reflected_in = ? WHERE reflected_in IS NULL AND seq <= ?",
                (bundle, seq),
            )
            return cur.rowcount

    # -- bundles -----------------------------------------------------------
    def create_bundle(self, kind: str, rule: str, mark: int) -> Bundle:
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO bundles(kind, rule, mark) VALUES (?, ?, ?)", (kind, rule, mark)
            )
            bid = int(cur.lastrowid)
        bundle = self.get_bundle(bid)
        assert bundle is not None
        return bundle

    def get_bundle(self, bundle: int) -> Bundle | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM bundles WHERE id = ?", (bundle,)).fetchone()
        if not row:
            return None
        return Bundle(
            id=row["id"],
            kind=row["kind"],
            rule=row["rule"],
            mark=row["mark"],
            cursor=row["cursor"],
            ready=bool(row["ready"]),
            note=row["note"],
        )

    def active_bundle(self, kind: str) -> Bundle | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bundles WHERE kind = ? ORDER BY id DESC LIMIT 1", (kind,)
            ).fetchone()
        return self.get_bundle(row["id"]) if row else None

    def update_bundle(self, bundle: int, **fields: Any) -> None:
        allowed = {"cursor", "ready", "note", "mark"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"cannot update bundle fields {sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = [int(v) if isinstance(v, bool) else v for v in fields.values()]
        with self._lock:
            self._conn.execute(f"UPDATE bundles SET {assignments} WHERE id = ?", (*values, bundle))

    def delete_bundles(self, kind: str | None = None) -> None:
        """Drop bundles and their stage rows in one transaction."""
        with self._tx() as c:
            if kind is None:
                ids = [r["id"] for r in c.execute("SELECT id FROM bundles")]
            else:
                ids = [r["id"] for r in c.execute("SELECT id FROM bundles WHERE kind = ?", (kind,))]
            for bid in ids:
                c.execute("DELETE FROM stage WHERE bundle = ?", (bid,))
                c.execute("DELETE FROM bundles WHERE id = ?", (bid,))

    # -- stage -------------------------------------------------------------
    def stage_put_if_current(
        self, bundle: int, new_key: str, old_key: str, version: int, payload: dict
    ) -> bool:
        """Insert/refresh a staged row only if it still describes the record.

        The check and the write are one transaction, so a delete or a newer
        write committed first makes this a no-op. That closes the
        resurrect-a-deleted-key race between a scan and the live write path.
        """
        encoded = self._encode(payload)
        with self._tx() as c:
            current = c.execute(
                "SELECT version, payload FROM records WHERE old_key = ?", (old_key,)
            ).fetchone()
            if not current or current["version"] != version or current["payload"] != encoded:
                return False
            existing = c.execute(
                "SELECT version FROM stage WHERE bundle = ? AND new_key = ? AND old_key = ?",
                (bundle, new_key, old_key),
            ).fetchone()
            if existing and existing["version"] >= version:
                return False
            c.execute(
                "INSERT INTO stage(bundle, new_key, old_key, version, payload) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(bundle, new_key, old_key) DO UPDATE SET "
                "version = excluded.version, payload = excluded.payload",
                (bundle, new_key, old_key, version, encoded),
            )
            return True

    def stage_delete(self, bundle: int, old_key: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM stage WHERE bundle = ? AND old_key = ?", (bundle, old_key)
            )

    def stage_rows(self, bundle: int) -> list[StagedRow]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT bundle, new_key, old_key, version, payload FROM stage "
                "WHERE bundle = ? ORDER BY new_key, old_key",
                (bundle,),
            ).fetchall()
        return [
            StagedRow(r["bundle"], r["new_key"], r["old_key"], r["version"], json.loads(r["payload"]))
            for r in rows
        ]

    def stage_all(self) -> list[StagedRow]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT bundle, new_key, old_key, version, payload FROM stage "
                "ORDER BY bundle, new_key, old_key"
            ).fetchall()
        return [
            StagedRow(r["bundle"], r["new_key"], r["old_key"], r["version"], json.loads(r["payload"]))
            for r in rows
        ]

    # -- index -------------------------------------------------------------
    def build_index(self, generation: int, rows: Iterable[tuple[str, str, dict, int]]) -> int:
        with self._tx() as c:
            c.execute("DELETE FROM idx WHERE generation = ?", (generation,))
            n = 0
            for new_key, old_key, payload, version in rows:
                c.execute(
                    "INSERT INTO idx(generation, new_key, old_key, payload, version) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (generation, new_key, old_key, self._encode(payload), version),
                )
                n += 1
            return n

    def idx_upsert(self, generation: int, new_key: str, old_key: str, payload: dict, version: int) -> None:
        with self._tx() as c:
            c.execute(
                "DELETE FROM idx WHERE generation = ? AND old_key = ? AND new_key != ?",
                (generation, old_key, new_key),
            )
            c.execute(
                "INSERT INTO idx(generation, new_key, old_key, payload, version) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(generation, new_key, old_key) DO UPDATE SET "
                "payload = excluded.payload, version = excluded.version",
                (generation, new_key, old_key, self._encode(payload), version),
            )

    def idx_delete(self, generation: int, old_key: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM idx WHERE generation = ? AND old_key = ?", (generation, old_key)
            )

    def drop_generation(self, generation: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM idx WHERE generation = ?", (generation,))

    def _idx_rows(self, sql: str, args: tuple) -> list[StagedRow]:
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [
            StagedRow(r["generation"], r["new_key"], r["old_key"], r["version"], json.loads(r["payload"]))
            for r in rows
        ]

    def idx_lookup(self, generation: int, new_key: str) -> list[StagedRow]:
        return self._idx_rows(
            "SELECT generation, new_key, old_key, version, payload FROM idx "
            "WHERE generation = ? AND new_key = ? ORDER BY old_key",
            (generation, new_key),
        )

    def idx_all(self, generation: int) -> list[StagedRow]:
        return self._idx_rows(
            "SELECT generation, new_key, old_key, version, payload FROM idx "
            "WHERE generation = ? ORDER BY new_key, old_key",
            (generation,),
        )

    def idx_count(self, generation: int) -> int:
        with self._lock:
            return int(
                self._conn.execute(
                    "SELECT COUNT(*) n FROM idx WHERE generation = ?", (generation,)
                ).fetchone()["n"]
            )

    # -- resolutions -------------------------------------------------------
    def set_resolution(
        self, new_key: str, mode: str, kept: str | None, snapshot: dict[str, int], reason: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO resolutions(new_key, kept, mode, snapshot, reason) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(new_key) DO UPDATE SET kept = excluded.kept, "
                "mode = excluded.mode, snapshot = excluded.snapshot, reason = excluded.reason",
                (new_key, kept, mode, json.dumps(snapshot, sort_keys=True), reason),
            )

    def get_resolution(self, new_key: str) -> tuple[str, str | None, dict[str, int], str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT mode, kept, snapshot, reason FROM resolutions WHERE new_key = ?",
                (new_key,),
            ).fetchone()
        if not row:
            return None
        return row["mode"], row["kept"], json.loads(row["snapshot"]), row["reason"]

    def all_resolutions(self) -> dict[str, tuple[str, str | None, dict[str, int], str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT new_key, mode, kept, snapshot, reason FROM resolutions"
            ).fetchall()
        return {
            r["new_key"]: (r["mode"], r["kept"], json.loads(r["snapshot"]), r["reason"])
            for r in rows
        }

    def clear_resolutions(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM resolutions")

    def dropped_keys(self) -> set[str]:
        """Old keys an explicit ``keep_one`` decision intentionally unindexed."""
        dropped: set[str] = set()
        for mode, kept, snapshot, _reason in self.all_resolutions().values():
            if mode == "keep_one":
                dropped.update(k for k in snapshot if k != kept)
        return dropped

    # -- diagnostics -------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            meta = {
                r["name"]: r["value"]
                for r in self._conn.execute("SELECT name, value FROM meta ORDER BY name")
            }
            bundles = [dict(r) for r in self._conn.execute("SELECT * FROM bundles ORDER BY id")]
        return {"meta": meta, "bundles": bundles}

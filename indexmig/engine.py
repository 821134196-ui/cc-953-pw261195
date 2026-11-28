"""A small, from-scratch index migrator.

What "changing the ordering rule" means
---------------------------------------
An index is an ordered map ``new_key -> records``. Changing the rule can make
distinct old keys compare equal: ``"Alpha"`` and ``"alpha"`` both become
``"alpha"``. That breaks two things a healthy index guarantees:

* an equality lookup no longer has one answer;
* an inclusive range may cover several records at one key position.

The migrator keeps the old index (generation 0) and the new index (generation
1) side by side. Two paths lead to generation 1.

Freeze path -- ``freeze_copy()`` -> ``run_copy()`` -> ``switch()``
    Stop accepting writes, scan the frozen records into a copy bundle, switch.
    ``switch`` verifies that the write trail has not moved past the freeze mark,
    so "writes really stopped" is a checked precondition rather than a comment.
    There is no delta to apply: the only safe delta is the empty one.

Overlap path -- ``start_pointwise()`` -> ``run_pointwise()`` -> ``switch()``
    Keep accepting writes. Writes go to the old index and the write-ahead trail;
    the scan fills a bundle from the old index; at switch the unreflected trail
    suffix is applied as a **catch-up delta**, newest version per key winning.
    Another write after the wait is impossible because the switch holds the
    writer lock. The delta is what makes a scan that ran concurrently with
    writes correct: a record the scan captured at an old version is overridden,
    a new key is added, a delete removes the stale row.

Both paths share one rule: **never merge two values**. A merged group is either

* *decided before the switch* to one survivor (``resolve(new_key, keep_old,
  reason)``). The new index then contains only that survivor. A later write to
  a dropped old key raises ``CollisionError`` instead of quietly reviving it.
  The decision records the versions it saw; if a concurrent write adds or
  rewrites a member, ``switch`` raises ``StaleResolution`` rather than apply a
  decision to data it never saw. With writes still flowing this is inherently
  racy, which is the point of the second option;
* *deferred*: ``switch(on_unresolved="keep_all")`` materialises every row and
  marks the group ambiguous. ``lookup``/``range`` raise ``CollisionError`` over
  it until ``adjudicate`` records an explicit winner. Deferral is never counted
  as resolution.

``switch`` with the default ``on_unresolved="raise"`` refuses to publish a
group nobody decided. Publishing by silently picking one value is the failure
mode this module exists to make impossible.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping, Sequence

from .catalog import Bundle, Catalog, StagedRow, WriteEntry
from .errors import (
    CollisionError,
    Incomplete,
    MigrationError,
    NoSuchBundle,
    NotReady,
    StaleResolution,
    WritesFrozen,
)
from .rules import CollisionGroup, OrderingRule, Record, rule_by_name

# States, persisted so a reopened engine resumes the same machine.
LIVE = "live"                # generation 0 only, accepting writes
COPYING = "copying"          # frozen; copy bundle filling
COPY_READY = "copy_ready"    # frozen; copy complete, awaiting switch
POINTWISE = "pointwise"      # accepting writes into the old index + trail
SWITCHED = "switched"        # new generation accepting; both indexes live
ROLLED_BACK = "rolled_back"  # migration abandoned; old index accepting
FINALISED = "finalised"      # old generation dropped; migration over

_ACCEPTING = {LIVE, POINTWISE, SWITCHED, ROLLED_BACK, FINALISED}
_GEN0 = 0


@dataclass(frozen=True)
class Resolution:
    """An explicit decision about a group the new rule merges.

    ``keep_one`` keeps ``old_key`` and drops the rest. ``keep_all`` defers:
    every row stays and the group remains ambiguous, so reads raise until
    ``adjudicate``. There is no third, value-mixing mode.
    """

    new_key: str
    mode: str
    old_key: str | None
    reason: str

    def __post_init__(self) -> None:
        if self.mode not in {"keep_one", "keep_all"}:
            raise ValueError(f"unknown resolution mode {self.mode!r}")
        if self.mode == "keep_one" and not self.old_key:
            raise ValueError("keep_one requires old_key")

    @classmethod
    def keep(cls, new_key: str, old_key: str, reason: str) -> "Resolution":
        return cls(str(new_key), "keep_one", old_key, reason)

    @classmethod
    def defer(cls, new_key: str, reason: str) -> "Resolution":
        return cls(str(new_key), "keep_all", None, reason)


@dataclass
class SwitchReport:
    generation: int
    previous_generation: int
    state: str
    rows: int
    records: int
    delta_writes: int
    resolved_groups: list[tuple[str, str]]
    deferred_groups: list[tuple[str, list[str]]]


@dataclass
class RangeEntry:
    new_key: str
    old_key: str
    payload: dict
    version: int
    merged: bool = False


@dataclass
class RangeResult:
    low: Hashable
    high: Hashable
    entries: list[RangeEntry]
    merged_groups: list[CollisionGroup] = field(default_factory=list)


@dataclass
class VerifyReport:
    generation: int
    rule: str
    expected: int
    found: int
    missing: list[str]
    unexpected: list[str]
    wrong_version: list[str]
    intentionally_dropped: list[str]
    merged_groups: dict[str, list[str]]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.wrong_version)


class Migration:
    """Owns the state machine, the write path, and the read semantics."""

    def __init__(
        self,
        catalog: Catalog,
        old_rule: OrderingRule | str,
        new_rule: OrderingRule | str,
        *,
        chunk: int = 2,
    ) -> None:
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        self.catalog = catalog
        self.old_rule = old_rule if isinstance(old_rule, OrderingRule) else rule_by_name(old_rule)
        self.new_rule = new_rule if isinstance(new_rule, OrderingRule) else rule_by_name(new_rule)
        self.chunk = chunk
        self._writer = threading.RLock()

    # ------------------------------------------------------------------ setup
    @classmethod
    def create(
        cls,
        path: str,
        old_rule: OrderingRule | str,
        new_rule: OrderingRule | str,
        records: Mapping[str, Record] | None = None,
        *,
        chunk: int = 2,
    ) -> "Migration":
        catalog = Catalog(path)
        mig = cls(catalog, old_rule, new_rule, chunk=chunk)
        mig._initialise(records or {})
        return mig

    @classmethod
    def reopen(
        cls, path: str, old_rule: OrderingRule | str, new_rule: OrderingRule | str
    ) -> "Migration":
        return cls(Catalog(path), old_rule, new_rule)

    def _initialise(self, records: Mapping[str, Record]) -> None:
        if self.catalog.get_meta("state") is not None:
            raise MigrationError("catalog already initialised")
        with self._writer:
            for old_key, payload in records.items():
                entry = self.catalog.commit_write(old_key, "put", payload, reflected_in=-1)
                self.catalog.idx_upsert(
                    _GEN0, self.old_rule.key(payload), old_key, payload, entry.version
                )
            self.catalog.set_meta_many(
                [
                    ("state", LIVE),
                    ("accepting_generation", _GEN0),
                    ("previous_generation", None),
                    ("live_generations", json.dumps([_GEN0])),
                    ("generation_rules", json.dumps({str(_GEN0): self.old_rule.name})),
                    ("old_rule", self.old_rule.name),
                    ("new_rule", self.new_rule.name),
                    ("next_generation", 1),
                ]
            )

    def close(self) -> None:
        self.catalog.close()

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> str:
        return self.catalog.get_meta("state") or LIVE

    @property
    def accepting_generation(self) -> int:
        return int(self.catalog.get_meta("accepting_generation") or _GEN0)

    @property
    def previous_generation(self) -> int | None:
        raw = self.catalog.get_meta("previous_generation")
        return None if raw in (None, "") else int(raw)

    @property
    def live_generations(self) -> list[int]:
        return json.loads(self.catalog.get_meta("live_generations") or "[]")

    @property
    def generation_rules(self) -> dict[int, str]:
        raw = json.loads(self.catalog.get_meta("generation_rules") or "{}")
        return {int(k): v for k, v in raw.items()}

    def rule_for(self, generation: int) -> OrderingRule:
        name = self.generation_rules.get(generation)
        if name is None:
            raise MigrationError(f"generation {generation} has no rule")
        if name == self.old_rule.name:
            return self.old_rule
        if name == self.new_rule.name:
            return self.new_rule
        return rule_by_name(name)

    @property
    def accepting_rule(self) -> OrderingRule:
        return self.rule_for(self.accepting_generation)

    def _set_state(self, state: str, **meta: Any) -> None:
        self.catalog.set_meta_many([("state", state), *meta.items()])

    # ------------------------------------------------------------------ writes
    def put(self, old_key: str, payload: Record) -> int:
        return self._write(old_key, "put", payload)

    def delete(self, old_key: str) -> int:
        return self._write(old_key, "delete", None)

    def _write(self, old_key: str, op: str, payload: Record | None) -> int:
        """The single serialisation point for accepted writes.

        Order inside the lock: reject-if-frozen, reject-if-explicitly-dropped,
        append the trail entry, apply it to every live generation under that
        generation's own rule. The trail entry is left unreflected so a running
        bundle can claim it as a catch-up delta; ``switch`` claims whatever is
        left under the same lock.
        """
        with self._writer:
            state = self.state
            if state in {COPYING, COPY_READY}:
                raise WritesFrozen(
                    f"writes are frozen during {state}; the freeze path has no delta bundle"
                )
            if state not in _ACCEPTING:
                raise NotReady(f"state {state!r} does not accept writes")
            if op == "put" and payload is None:
                raise ValueError("put requires a payload")
            if op == "put":
                self._reject_dropped(old_key, payload)

            entry = self.catalog.commit_write(old_key, op, payload, reflected_in=None)
            for generation in self.live_generations:
                rule = self.rule_for(generation)
                if op == "put":
                    self.catalog.idx_upsert(
                        generation, rule.key(payload), old_key, payload, entry.version
                    )
                else:
                    self.catalog.idx_delete(generation, old_key)
            return entry.seq

    def _reject_dropped(self, old_key: str, payload: Record) -> None:
        """Never let a write silently revive a value dropped by adjudication.

        Once a group is decided with ``keep_one``, that new key has exactly one
        value. Any other old key claiming it -- the losers from the decision or a
        brand-new key that happens to normalise there -- raises ``CollisionError``.
        The alternative (add the row and let the group become ambiguous again)
        would turn a decision the operator made into a silent may-be. Re-adjudicate
        explicitly if the new value should win.
        """
        generation = self.accepting_generation
        if generation == _GEN0:
            return
        new_key = self.rule_for(generation).key(payload)
        res = self.catalog.get_resolution(str(new_key))
        if res is None:
            return
        mode, kept, snapshot, reason = res
        if mode == "keep_one" and old_key != kept:
            raise CollisionError(
                new_key,
                set(snapshot) | {old_key},
                f"write to {old_key!r} conflicts with the keep_one decision "
                f"(kept {kept!r}: {reason})",
            )

    # ----------------------------------------------------------- freeze path
    def freeze_copy(self) -> Bundle:
        """Stop accepting writes and open a copy bundle.

        The returned bundle carries the freeze mark. ``switch`` re-checks the
        trail against it, turning "writes really stopped" into a verified
        precondition.
        """
        with self._writer:
            if self.state not in {LIVE, ROLLED_BACK}:
                raise NotReady(f"freeze_copy from state {self.state!r}")
            mark = self.catalog.latest_seq()
            bundle = self.catalog.create_bundle("copy", self.new_rule.name, mark)
            self._set_state(COPYING, copy_bundle=bundle.id, previous_generation=None)
            return bundle

    def step_copy(self, limit: int | None = None) -> dict[str, int]:
        """Copy at most ``limit`` records; resumable via the persisted cursor."""
        limit = self.chunk if limit is None else limit
        bundle = self._active("copy")
        if self.state not in {COPYING, COPY_READY}:
            raise NotReady(f"step_copy in state {self.state!r}")
        if bundle.ready:
            return {"scanned": 0, "staged": 0, "remaining": 0}

        rows = self.catalog.records_after(bundle.cursor, limit)
        staged = 0
        for old_key, payload, version in rows:
            new_key = self.new_rule.key(payload)
            if self.catalog.stage_put_if_current(bundle.id, new_key, old_key, version, payload):
                staged += 1
        last = rows[-1][0] if rows else bundle.cursor
        remaining = len(self.catalog.records_after(last, 1))
        if last is not None:
            self.catalog.update_bundle(bundle.id, cursor=last)
        if not remaining:
            self.catalog.update_bundle(bundle.id, ready=True)
            self._set_state(COPY_READY)
        return {"scanned": len(rows), "staged": staged, "remaining": remaining}

    def run_copy(self) -> Bundle:
        while not self._active("copy").ready:
            self.step_copy()
        return self._active("copy")

    # -------------------------------------------------------- overlap path
    def start_pointwise(self) -> Bundle:
        """Keep accepting writes; build the new index beside the old one."""
        with self._writer:
            if self.state not in {LIVE, ROLLED_BACK}:
                raise NotReady(f"start_pointwise from state {self.state!r}")
            mark = self.catalog.latest_seq()
            bundle = self.catalog.create_bundle("pointwise", self.new_rule.name, mark)
            self._set_state(POINTWISE, pointwise_bundle=bundle.id, previous_generation=None)
            return bundle

    def step_pointwise(self, limit: int | None = None) -> dict[str, int]:
        """Scan at most ``limit`` records into the pending bundle.

        The scan revisits the **current** record, so a write that lands between
        chunks may already be captured; the switch delta then applies the same
        version again (idempotent) or a newer one. A write that lands for a key
        the cursor already passed is left entirely to the delta. Either way the
        version check in ``stage_put_if_current`` prevents the scan from ever
        overwriting or resurrecting a newer state.
        """
        limit = self.chunk if limit is None else limit
        bundle = self._active("pointwise")
        if self.state != POINTWISE:
            raise NotReady(f"step_pointwise in state {self.state!r}")
        if bundle.ready:
            return {"scanned": 0, "staged": 0, "remaining": 0}

        rows = self.catalog.records_after(bundle.cursor, limit)
        staged = 0
        for old_key, payload, version in rows:
            new_key = self.new_rule.key(payload)
            if self.catalog.stage_put_if_current(bundle.id, new_key, old_key, version, payload):
                staged += 1
        last = rows[-1][0] if rows else bundle.cursor
        remaining = len(self.catalog.records_after(last, 1))
        if last is not None:
            self.catalog.update_bundle(bundle.id, cursor=last)
        if not remaining:
            self.catalog.update_bundle(bundle.id, ready=True)
        return {"scanned": len(rows), "staged": staged, "remaining": remaining}

    def run_pointwise(self) -> Bundle:
        while not self._active("pointwise").ready:
            self.step_pointwise()
        return self._active("pointwise")

    # ---------------------------------------------------------------- inspect
    def _active(self, kind: str) -> Bundle:
        bundle = self.catalog.active_bundle(kind)
        if bundle is None:
            raise NoSuchBundle(f"no {kind} bundle exists")
        return bundle

    def pending_bundle(self) -> Bundle:
        return self._switch_bundle()

    def collision_groups(self) -> list[CollisionGroup]:
        """Groups the new rule merges, from rows materialised in bundles so far.

        This is the live pre-switch view. Under the overlap path more writes may
        still arrive, so a decision based on it can go stale; that is reported
        by ``switch`` rather than assumed away.
        """
        per_key: dict[str, dict[str, int]] = {}
        for row in self.catalog.stage_all():
            per_key.setdefault(row.new_key, {})[row.old_key] = row.version
        return [
            CollisionGroup(new_key, frozenset(keys), len(keys))
            for new_key, keys in sorted(per_key.items())
            if len(keys) > 1
        ]

    def unresolved_groups(self) -> list[CollisionGroup]:
        return [
            group
            for group in self.collision_groups()
            if self.catalog.get_resolution(group.new_key) is None
        ]

    def resolve(self, new_key: str, keep_old_key: str | None, reason: str) -> Resolution:
        """Record a pre-switch decision, validated against the staged group.

        The snapshot stores each old key's staged version, so a write that adds
        or rewrites a member invalidates the decision (``StaleResolution``)
        instead of being silently applied under it. ``keep_old_key=None`` is an
        explicit deferral, not a decision.
        """
        new_key = str(new_key)
        versions = self._staged_versions(new_key)
        if keep_old_key is not None and keep_old_key not in versions:
            raise KeyError(f"{keep_old_key!r} is not in the staged group for {new_key!r}")
        if keep_old_key is None:
            resolution = Resolution.defer(new_key, reason)
            self.catalog.set_resolution(new_key, "keep_all", None, versions, reason)
        else:
            resolution = Resolution.keep(new_key, keep_old_key, reason)
            self.catalog.set_resolution(new_key, "keep_one", keep_old_key, versions, reason)
        return resolution

    def _staged_versions(self, new_key: str) -> dict[str, int]:
        return {
            row.old_key: row.version
            for row in self.catalog.stage_all()
            if row.new_key == new_key
        }

    # ---------------------------------------------------------------- switch
    def switch(
        self,
        *,
        generation: int | None = None,
        resolutions: Mapping[str, Resolution] | None = None,
        on_unresolved: str = "raise",
    ) -> SwitchReport:
        """Build the next generation and flip acceptance to it.

        ``on_unresolved`` is the only way to tolerate an ambiguous group:

        * ``"raise"`` (default) -- refuse; nothing is switched;
        * ``"keep_all"`` -- materialise every row, leaving the group ambiguous
          so reads raise until ``adjudicate``.

        In both cases the index contains exactly the rows the policy names.
        ``keep_one`` drops losers explicitly; it never substitutes one value for
        another.
        """
        if on_unresolved not in {"raise", "keep_all"}:
            raise ValueError("on_unresolved must be 'raise' or 'keep_all'")
        with self._writer:
            if self.state not in {COPY_READY, POINTWISE}:
                raise NotReady(f"switch from state {self.state!r}")
            bundle = self._switch_bundle()
            if not bundle.ready:
                raise NotReady(f"bundle {bundle.id} has not finished scanning")
            mark = self.catalog.latest_seq()
            if self.state == COPY_READY and mark != bundle.mark:
                raise WritesFrozen(
                    "write trail advanced past the freeze mark; the freeze was not exclusive"
                )
            # The scan is authoritative for everything at or before the mark: it
            # walks the current records and reaches every key. The delta exists
            # only for writes that landed *after* the bundle was marked, because
            # those may target keys the cursor has already passed. On the freeze
            # path the window is provably empty (asserted above).
            delta = self.catalog.unreflected(above=bundle.mark, through=mark)


            materialised, deferred = self._materialise(delta, resolutions or {}, on_unresolved)
            intentionally_dropped = set(self.catalog.dropped_keys())
            self._assert_complete(materialised, intentionally_dropped)

            generation = self._next_generation() if generation is None else generation
            rules = self.generation_rules
            if generation in rules:
                raise MigrationError(f"generation {generation} already exists")
            self.catalog.build_index(
                generation,
                [
                    (row.new_key, row.old_key, row.payload, row.version)
                    for row in materialised.values()
                ],
            )
            rules[generation] = self.new_rule.name
            previous = self.accepting_generation
            live = sorted(set(self.live_generations) | {generation})
            self._set_state(
                SWITCHED,
                accepting_generation=generation,
                previous_generation=previous,
                live_generations=json.dumps(live),
                generation_rules=json.dumps({str(k): v for k, v in rules.items()}),
                next_generation=generation + 1,
                switch_mark=mark,
            )
            # The delta is baked into the index; claim it so a later generation
            # can never apply it a second time.
            self.catalog.claim_through(bundle.id, mark)
            self.catalog.delete_bundles()

            resolved = sorted(
                {
                    row.new_key
                    for row in materialised.values()
                    if (res := self.catalog.get_resolution(row.new_key)) is not None
                    and res[0] == "keep_one"
                }
            )
            return SwitchReport(
                generation=generation,
                previous_generation=previous,
                state=self.state,
                rows=len(materialised),
                records=self.catalog.count_records(),
                delta_writes=len(delta),
                resolved_groups=[
                    (key, self.catalog.get_resolution(key)[1])  # type: ignore[index]
                    for key in resolved
                ],
                deferred_groups=deferred,
            )

    def _switch_bundle(self) -> Bundle:
        kind = "copy" if self.state == COPY_READY else "pointwise"
        return self._active(kind)

    def _next_generation(self) -> int:
        value = int(self.catalog.get_meta("next_generation") or 1)
        if value <= _GEN0:
            raise MigrationError("generation counter corrupted")
        return value

    def _materialise(
        self,
        delta: Sequence[WriteEntry],
        resolutions: Mapping[str, Resolution],
        on_unresolved: str,
    ) -> tuple[dict[tuple[str, str], StagedRow], list[tuple[str, list[str]]]]:
        """Combine bundle rows and the catch-up delta, newest version per key.

        Bundle rows may be stale (the scan ran concurrently with writes); the
        delta is newest-per-key already, and a delete removes any row at or
        below its version. A row whose record has since vanished or moved to a
        newer version is dropped here -- it belongs to the newer owner, which
        the delta supplies.
        """
        by_old: dict[str, StagedRow] = {}
        for row in self.catalog.stage_all():
            previous = by_old.get(row.old_key)
            if previous is None or row.version > previous.version:
                by_old[row.old_key] = row
        for entry in delta:
            previous = by_old.get(entry.old_key)
            if entry.op == "delete":
                if previous is not None and previous.version <= entry.version:
                    by_old.pop(entry.old_key, None)
                continue
            assert entry.payload is not None
            if previous is None or previous.version < entry.version:
                by_old[entry.old_key] = StagedRow(
                    bundle=-1,
                    new_key=str(self.new_rule.key(entry.payload)),
                    old_key=entry.old_key,
                    version=entry.version,
                    payload=entry.payload,
                )
        # Drop anything the logical store has since deleted or rewritten. After
        # the delta merge this should be a no-op; it is the final consistency
        # check that makes a hole visible here rather than at read time.
        live_versions = {old_key: version for old_key, _p, version in self.catalog.iter_records()}
        for old_key in list(by_old):
            version = live_versions.get(old_key)
            if version is None or by_old[old_key].version < version:
                by_old.pop(old_key)

        groups: dict[str, list[StagedRow]] = {}
        for row in by_old.values():
            groups.setdefault(row.new_key, []).append(row)

        decisions = self._effective_decisions(groups, resolutions)
        materialised: dict[tuple[str, str], StagedRow] = {}
        deferred: list[tuple[str, list[str]]] = []
        for new_key, rows in sorted(groups.items()):
            decision = decisions.get(new_key)
            if len(rows) == 1:
                row = rows[0]
                # A surviving decision must still name the row that exists.
                # If the chosen survivor was deleted and only a loser remains,
                # applying the decision would either drop a live record or
                # pretend a different key was chosen. Refuse instead.
                if decision is not None and decision.mode == "keep_one" and decision.old_key != row.old_key:
                    snapshot = (self.catalog.get_resolution(new_key) or (None, None, {}, None))[2]
                    raise StaleResolution(new_key, set(snapshot), {row.old_key})
                materialised[(new_key, row.old_key)] = row
                continue
            if decision is None:
                if on_unresolved == "raise":
                    raise CollisionError(
                        new_key,
                        {r.old_key for r in rows},
                        "unresolved collision at switch",
                    )
                decision = Resolution.defer(new_key, "deferred at switch")
            if decision.mode == "keep_all":
                for row in rows:
                    materialised[(new_key, row.old_key)] = row
                deferred.append((new_key, sorted(r.old_key for r in rows)))
                continue
            survivor = self._apply_keep_one(new_key, rows, decision)
            materialised[(new_key, survivor.old_key)] = survivor
        return materialised, deferred

    def _effective_decisions(
        self, groups: Mapping[str, list[StagedRow]], overrides: Mapping[str, Resolution]
    ) -> dict[str, Resolution]:
        decisions: dict[str, Resolution] = {}
        for new_key, decision in overrides.items():
            decisions[str(new_key)] = decision
        for new_key in groups:
            if new_key in decisions:
                continue
            stored = self.catalog.get_resolution(new_key)
            if stored is None:
                continue
            mode, kept, _snapshot, reason = stored
            decisions[new_key] = Resolution(new_key, mode, kept or None, reason)
        return decisions

    def _apply_keep_one(
        self, new_key: str, rows: list[StagedRow], decision: Resolution
    ) -> StagedRow:
        """Validate and apply a survivor decision; never silently loses a write.

        Raises ``StaleResolution`` if the group gained a member or a loser was
        rewritten since the decision recorded its snapshot. In either case
        applying the decision would discard a write the operator never saw.
        """
        stored = self.catalog.get_resolution(new_key)
        if stored is None:
            snapshot = {r.old_key: r.version for r in rows}
            self.catalog.set_resolution(
                new_key, "keep_one", decision.old_key, snapshot, decision.reason
            )
            stored = self.catalog.get_resolution(new_key)
            assert stored is not None
        mode, kept, snapshot, _reason = stored
        current = {r.old_key for r in rows}
        stale = mode != "keep_one" or kept != decision.old_key or bool(current - set(snapshot))
        stale = stale or any(
            r.version != snapshot[r.old_key]
            for r in rows
            if r.old_key in snapshot and r.old_key != decision.old_key
        )
        survivor = next((r for r in rows if r.old_key == decision.old_key), None)
        if stale or survivor is None:
            raise StaleResolution(new_key, set(snapshot), current)
        return survivor

    def _assert_complete(
        self, materialised: Mapping[tuple[str, str], StagedRow], dropped: set[str]
    ) -> None:
        """Refuse to publish an index that silently lost records.

        Every live record, except one an explicit ``keep_one`` decision dropped,
        must be represented at a version no older than the record's own. A hole
        means the scan/delta combination missed something; publishing would turn
        it into a lookup miss indistinguishable from a deletion.
        """
        present = {row.old_key: row.version for row in materialised.values()}
        missing: list[str] = []
        stale: list[str] = []
        for old_key, _payload, version in self.catalog.iter_records():
            if old_key in dropped:
                continue
            if old_key not in present:
                missing.append(old_key)
            elif present[old_key] < version:
                stale.append(old_key)
        if missing or stale:
            raise Incomplete(
                f"cannot switch: {len(missing)} records absent from bundles "
                f"(e.g. {sorted(missing)[:5]}), {len(stale)} stale "
                f"(e.g. {sorted(stale)[:5]})"
            )

    # ------------------------------------------------------------------ reads
    def lookup(self, new_key: Hashable) -> dict:
        """Equality lookup under the accepting rule.

        Raises ``CollisionError`` when the rule makes the lookup ambiguous.
        Returning one of several values -- or a list a caller might treat as a
        single value -- is exactly the silent merge this migrator exists to
        prevent.
        """
        generation = self.accepting_generation
        key = str(new_key)
        rows = self.catalog.idx_lookup(generation, key)
        if len(rows) > 1:
            raise CollisionError(
                key,
                {r.old_key for r in rows},
                f"equality lookup is ambiguous under rule {self.rule_for(generation).name!r}",
            )
        return rows[0].payload if rows else {}

    def get(self, old_key: str) -> dict:
        """Fetch by the *old* key, regardless of rule or generation.

        This is the escape hatch for a caller that holds the physical key and
        wants its record. It never consults the ambiguous new index, so it is
        always unambiguous -- which is precisely why it must not be used to
        answer a query expressed in new-rule terms.
        """
        found = self.catalog.get_record(old_key)
        return found[0] if found else {}

    def range(
        self, low_key: Hashable, high_key: Hashable, *, mode: str = "strict"
    ) -> RangeResult:
        """Inclusive range over the accepting rule's key order.

        ``mode="strict"`` raises if any new key inside the range carries more
        than one old key: the index cannot answer "what is at key K" there, so
        it must not pretend. ``mode="records"`` returns each underlying record
        tagged ``merged=True`` -- safe for scanning records, unsafe for treating
        the result as a map.
        """
        if mode not in {"strict", "records"}:
            raise ValueError("mode must be 'strict' or 'records'")
        generation = self.accepting_generation
        rule = self.rule_for(generation)
        lo = rule.order(low_key)
        hi = rule.order(high_key)
        if lo > hi:
            raise ValueError(f"low bound {lo!r} sorts after high bound {hi!r}")

        rows = [
            row
            for row in self.catalog.idx_all(generation)
            if lo <= rule.order(row.new_key) <= hi
        ]
        grouped: dict[str, list[StagedRow]] = {}
        for row in rows:
            grouped.setdefault(row.new_key, []).append(row)
        merged = [
            CollisionGroup(key, frozenset(r.old_key for r in group), len(group))
            for key, group in sorted(grouped.items())
            if len(group) > 1
        ]
        if merged and mode == "strict":
            raise CollisionError(
                merged[0].new_key,
                set(merged[0].old_keys),
                f"range [{low_key!r}, {high_key!r}] covers a merged group under "
                f"rule {rule.name!r}",
            )
        entries = [
            RangeEntry(
                new_key=row.new_key,
                old_key=row.old_key,
                payload=row.payload,
                version=row.version,
                merged=len(grouped[row.new_key]) > 1,
            )
            for row in rows
        ]
        entries.sort(key=lambda e: (rule.order(e.new_key), e.old_key))
        return RangeResult(lo, hi, entries, merged)

    def list_keys(self) -> list[tuple[str, str]]:
        """The accepting index as ``(new_key, old_key)``; no ambiguity check."""
        return [
            (row.new_key, row.old_key)
            for row in self.catalog.idx_all(self.accepting_generation)
        ]

    # ------------------------------------------------------- post-switch ops
    def adjudicate(self, new_key: str, keep_old_key: str, reason: str) -> None:
        """Resolve a deferred group explicitly, after the switch.

        Deleting the losing rows and recording the decision is the only way a
        group stops raising; the engine never infers a winner from timestamps,
        sizes, or values. Because the snapshot is taken here, a concurrent write
        to a loser would make a later ``StaleResolution`` visible only if the
        decision is re-used; the write itself already landed in the index
        through the normal write path and is never discarded.
        """
        with self._writer:
            generation = self.accepting_generation
            rows = self.catalog.idx_lookup(generation, str(new_key))
            if len(rows) < 2:
                raise NotReady(f"{new_key!r} is not a deferred group")
            if not any(r.old_key == keep_old_key for r in rows):
                raise KeyError(f"{keep_old_key!r} is not present under {new_key!r}")
            snapshot = {r.old_key: r.version for r in rows}
            self.catalog.set_resolution(str(new_key), "keep_one", keep_old_key, snapshot, reason)
            for row in rows:
                if row.old_key != keep_old_key:
                    self.catalog.idx_delete(generation, row.old_key)

    def rollback(self) -> None:
        """Abandon the migration and return acceptance to the previous generation.

        Every write since the switch was applied to both generations under their
        own rules, so the old index is current; reverting is a pin flip. The new
        generation's index and decisions are dropped because that index is no
        longer authoritative and keeping it would let a later switch reuse stale
        rows. After ``finalise`` there is nothing to return to and this raises.
        """
        with self._writer:
            if self.state != SWITCHED:
                raise NotReady(f"rollback from state {self.state!r}")
            previous = self.previous_generation
            if previous is None or previous not in self.live_generations:
                raise NotReady("previous generation is no longer live")
            abandoned = self.accepting_generation
            self.catalog.drop_generation(abandoned)
            self.catalog.clear_resolutions()
            self.catalog.delete_bundles()
            rules = self.generation_rules
            rules.pop(abandoned, None)
            self._set_state(
                ROLLED_BACK,
                accepting_generation=previous,
                previous_generation=None,
                live_generations=json.dumps([previous]),
                generation_rules=json.dumps({str(k): v for k, v in rules.items()}),
                # The abandoned generation number is reusable: its index and
                # rule assignment are gone, so nothing stale can be blended in.
                next_generation=abandoned,
            )

    def finalise(self) -> None:
        """Drop the old generation and all migration scaffolding in one step.

        After this, writes touch only the new index, rollback is impossible, and
        the old generation's rows are gone -- not hidden. Collision decisions are
        kept: they constrain writes for the life of the new generation, and
        clearing them would let a dropped key be revived silently after the
        expensive part of the migration had supposedly finished.
        """
        with self._writer:
            if self.state not in {SWITCHED}:
                raise NotReady(f"finalise from state {self.state!r}")
            generation = self.accepting_generation
            previous = self.previous_generation
            self.catalog.drop_generation(previous)
            self.catalog.delete_bundles()
            self._set_state(
                FINALISED,
                previous_generation=None,
                live_generations=json.dumps([generation]),
            )

    # -------------------------------------------------------------- recovery
    def recover(self) -> dict[str, int]:
        """Reconcile an open bundle against the record store after a crash.

        The scan cursor and stage rows are committed per chunk, so a normal
        restart resumes exactly where it stopped. This is the repair for the
        abnormal case -- a bundle whose stage rows were lost or truncated while
        the cursor claims to be further along. It is a full pass and therefore
        O(records), which is why it is an explicit recovery step and not part of
        ``step_pointwise``:

        * every live record is re-staged if the bundle has no row at its current
          version;
        * every staged row whose record is gone or has moved on is removed;
        * writes newer than the bundle mark are then re-staged from the trail.

        Idempotent: running it twice repairs nothing the second time.
        """
        repaired = 0
        with self._writer:
            if self.state not in {POINTWISE}:
                return {"repaired": 0}
            bundle = self.catalog.active_bundle("pointwise")
            if bundle is None:
                return {"repaired": 0}

            staged: dict[str, int] = {}
            for row in self.catalog.stage_all():
                if row.bundle == bundle.id:
                    staged[row.old_key] = max(staged.get(row.old_key, -1), row.version)

            live: dict[str, int] = {}
            for old_key, payload, version in self.catalog.iter_records():
                live[old_key] = version
                if staged.get(old_key, -1) < version:
                    new_key = self.new_rule.key(payload)
                    if self.catalog.stage_put_if_current(
                        bundle.id, new_key, old_key, version, payload
                    ):
                        repaired += 1

            for old_key, version in staged.items():
                if live.get(old_key, -1) < version:
                    # Deleted or rewritten behind the bundle's back. Remove the
                    # stale row; a current row (if any) was staged above.
                    self.catalog.stage_delete(bundle.id, old_key)
                    repaired += 1

            for entry in self.catalog.unreflected(through=self.catalog.latest_seq()):
                if entry.op != "put" or entry.payload is None:
                    continue
                new_key = self.new_rule.key(entry.payload)
                if self.catalog.stage_put_if_current(
                    bundle.id, new_key, entry.old_key, entry.version, entry.payload
                ):
                    repaired += 1
            return {"repaired": repaired}

    def verify(self, generation: int | None = None) -> VerifyReport:
        """Check a generation against the logical records and the rule.

        ``intentionally_dropped`` lists old keys an explicit ``keep_one``
        decision left unindexed; they are the only expected absences. Deferred
        groups appear in ``merged_groups``. Neither is hidden.
        """
        generation = self.accepting_generation if generation is None else generation
        rule = self.rule_for(generation)
        rows = self.catalog.idx_all(generation)
        by_old = {row.old_key: row for row in rows}
        expected = {
            old_key: (payload, version)
            for old_key, payload, version in self.catalog.iter_records()
        }
        dropped = set(self.catalog.dropped_keys())
        missing = sorted(set(expected) - set(by_old) - dropped)
        unexpected = sorted(set(by_old) - set(expected))
        wrong_version = sorted(
            old_key
            for old_key in set(expected) & set(by_old)
            if by_old[old_key].version != expected[old_key][1]
            or by_old[old_key].new_key != str(rule.key(expected[old_key][0]))
        )
        groups: dict[str, list[str]] = {}
        for row in rows:
            groups.setdefault(row.new_key, []).append(row.old_key)
        return VerifyReport(
            generation=generation,
            rule=rule.name,
            expected=len(expected),
            found=len(rows),
            missing=missing,
            unexpected=unexpected,
            wrong_version=wrong_version,
            intentionally_dropped=sorted(dropped & set(expected)),
            merged_groups={k: sorted(v) for k, v in groups.items() if len(v) > 1},
        )

    # ------------------------------------------------------------- utilities
    def report(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "accepting_generation": self.accepting_generation,
            "accepting_rule": self.accepting_rule.name,
            "previous_generation": self.previous_generation,
            "live_generations": self.live_generations,
            "records": self.catalog.count_records(),
            "writes": self.catalog.latest_seq(),
            "index_rows": self.catalog.idx_count(self.accepting_generation),
            "collisions": [
                (group.new_key, sorted(group.old_keys))
                for group in self.collision_groups()
            ],
        }

"""Failure types shared by the migration engine and the storage layer.

The rule that matters: nothing here is ever raised as a warning or swallowed.
``CollisionError`` in particular must never be caught by the engine and turned
into "pick one". It means the requested operation is ambiguous under the new
rule, and the only honest response is to stop and say so.
"""

from __future__ import annotations

from typing import Hashable


class MigrationError(Exception):
    """Base class for structured, recoverable migration failures."""


class WritesFrozen(MigrationError):
    """A write arrived while the freeze path was copying.

    The freeze path is safe only because acceptance really stops; a write past
    the freeze mark would have no delta to carry it.
    """


class NotReady(MigrationError):
    """The requested phase transition is not available in the current state."""


class NoSuchBundle(MigrationError):
    """A bundle referenced by the catalog no longer exists."""


class CollisionError(MigrationError):
    """An operation is ambiguous under the new rule; the migration refuses it.

    The engine never replaces one value with another, never averages, never
    drops a record implicitly. The caller (or operator) must resolve the group.
    """

    def __init__(self, new_key: Hashable, old_keys: set[Hashable], reason: str) -> None:
        self.new_key = new_key
        self.old_keys = frozenset(old_keys)
        self.reason = reason
        super().__init__(
            f"{reason}: new key {new_key!r} would merge old keys "
            f"{sorted(map(repr, self.old_keys))}"
        )


class StaleResolution(MigrationError):
    """A pre-switch conflict decision no longer covers its group.

    Either membership changed (a write introduced an old key the operator never
    adjudicated) or a key the decision intended to drop was rewritten since the
    decision. Applying the old decision would silently discard that write, so
    the decision is declared void and the switch refuses.
    """

    def __init__(self, new_key: Hashable, snapshot: set[Hashable], current: set[Hashable]) -> None:
        self.new_key = new_key
        self.snapshot = frozenset(snapshot)
        self.current = frozenset(current)
        super().__init__(
            f"resolution for {new_key!r} is stale: decided on "
            f"{sorted(map(repr, self.snapshot))}, group now "
            f"{sorted(map(repr, self.current))}"
        )


class Incomplete(MigrationError):
    """The prospective new index is missing live records.

    Raised instead of publishing. A missing row is indistinguishable from a
    deleted one at read time, so this is the last point at which a hole can be
    reported as a failure rather than served as an absence.
    """

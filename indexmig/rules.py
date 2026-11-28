"""Ordering rules for an on-disk index.

An *index order* is what the application means when it says "sorted". It decides
two things that a migration can silently get wrong:

1. ``key(record)`` -- a hashable grouping key. Read paths never return a bare
   record whose grouping key differs from the one they queried.
2. ``order(key)`` -- a sortable value. Range queries are expressed as
   ``(low_key, high_key)`` *inclusive*, i.e. every record whose key sorts
   between the two bounds.

The rules are deliberately abstract: they know nothing about storage,
concurrency, or generations. A rule change is therefore just a pair of values,
which keeps the interesting part of the problem (how to move from one rule to
another without losing writes) in the migration state machine rather than in
comparison code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Hashable

Record = dict[str, Any]


class OrderingRule:
    """Base class. Subclasses must be pure: no clocks, no randomness."""

    name: str = "abstract"

    def key(self, record: Record) -> Hashable:
        raise NotImplementedError

    def order(self, key: Hashable) -> Any:
        """Return a value whose natural Python ordering is the index order."""
        raise NotImplementedError

    def order_value(self, record: Record) -> Any:
        return self.order(self.key(record))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} {self.name!r}>"


class RawKeyRule(OrderingRule):
    """Identity rule: the stored key is used verbatim."""

    name = "raw"

    def key(self, record: Record) -> Hashable:
        return record["key"]

    def order(self, key: Hashable) -> Any:
        return key


class LowerKeyRule(OrderingRule):
    """Case-insensitive rule: ``"Alpha"`` and ``"alpha"`` are the same group.

    Two previously distinct keys collapse into one grouping key, and
    ``order()`` additionally folds away whitespace so that range queries are
    insensitive to incidental padding.
    """

    name = "lower"

    _space = re.compile(r"\s+")

    def key(self, record: Record) -> Hashable:
        return str(record["key"]).strip().lower()

    def order(self, key: Hashable) -> Any:
        return self._space.sub(" ", str(key).strip().lower())


class PrefixRule(OrderingRule):
    """First two characters, case-folded: a deliberately coarse rule.

    Useful for showing that collision groups can be large: ``"apple"``,
    ``"apricot"`` and ``"apartment"`` all collapse to ``"ap"``. The *old* rule
    remains the source of truth while the new one is being built.
    """

    name = "prefix2"

    def key(self, record: Record) -> Hashable:
        return str(record["key"]).strip().lower()[:2]

    def order(self, key: Hashable) -> Any:
        return key


RULES: dict[str, type[OrderingRule]] = {
    RawKeyRule.name: RawKeyRule,
    LowerKeyRule.name: LowerKeyRule,
    PrefixRule.name: PrefixRule,
}


def rule_by_name(name: str) -> OrderingRule:
    try:
        return RULES[name]()
    except KeyError:
        raise KeyError(f"unknown ordering rule {name!r}; known: {sorted(RULES)}") from None


@dataclass(frozen=True)
class CollisionGroup:
    """All old keys that the new rule would merge into one new key."""

    new_key: Hashable
    old_keys: frozenset
    records: int

    @property
    def is_collision(self) -> bool:
        return len(self.old_keys) > 1

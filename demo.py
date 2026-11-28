"""Run both migration paths against the same overlapping-key data.

Usage: python3 -I demo.py

The output is the explanation: watch which operation fails, which is merely
deferred, and which value is never invented.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from indexmig import CollisionError, Migration, StaleResolution  # noqa: E402

RECORDS = {
    "Apples": {"key": "Apples", "price": 3},
    "apples": {"key": "apples", "price": 5},   # same new key under lower-case rule
    "pears": {"key": "pears", "price": 2},
    "Zed": {"key": "Zed", "price": 9},
}


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def path_a() -> None:
    banner("PATH A - freeze, copy once, switch once")
    path = os.path.join(tempfile.mkdtemp(), "a.db")
    m = Migration.create(path, "raw", "lower", RECORDS)
    m.freeze_copy()
    m.run_copy()
    print("state:", m.state, "| writes accepted while frozen: 0 (they raise)")
    try:
        m.put("k", {"key": "k"})
    except Exception as exc:  # noqa: BLE001 - demonstrating the contract
        print("  write during freeze ->", type(exc).__name__)

    try:
        m.switch()
    except CollisionError as exc:
        print("switch refused:", exc)
        print("  nothing was published; accepting generation is still",
              m.accepting_generation)

    # The operator decides. This is a decision, not a merge.
    m.resolve("apples", "Apples", "title-case key is the canonical one")
    m.switch()
    print("after resolved switch: lookup('apples') =", m.lookup("apples"))
    print("  loser 'apples' is still in the record store:",
          m.get("apples"))
    try:
        m.put("apples", {"key": "apples", "price": 99})
    except CollisionError as exc:
        print("  writing the dropped key ->", type(exc).__name__, "(not revived)")
    print("  verify:", m.verify().ok, "| intentionally dropped:",
          m.verify().intentionally_dropped)


def path_b() -> None:
    banner("PATH B - keep writing, defer collision decisions")
    path = os.path.join(tempfile.mkdtemp(), "b.db")
    m = Migration.create(path, "raw", "lower", RECORDS, chunk=1)
    m.start_pointwise()
    m.step_pointwise()
    print("scan in progress; a write is accepted:",
          m.put("pears", {"key": "pears", "price": 4}))
    m.run_pointwise()
    try:
        m.switch()
    except CollisionError as exc:
        print("strict switch refused:", exc)
    report = m.switch(on_unresolved="keep_all")
    print("switch deferred the group:", report.deferred_groups)
    print("  both rows are indexed, tagged as ambiguous")

    for op in ("lookup", "range"):
        try:
            (m.lookup("apples") if op == "lookup" else m.range("a", "pears"))
        except CollisionError as exc:
            print(f"  {op} -> CollisionError: {exc.new_key} merges",
                  sorted(exc.old_keys))

    entries = m.range("a", "pears", mode="records").entries
    print("  range in records mode:", [(e.new_key, e.old_key, e.merged) for e in entries])

    # A concurrent write can invalidate a decision made before the switch.
    m2 = Migration.create(os.path.join(tempfile.mkdtemp(), "b2.db"), "raw", "lower", RECORDS)
    m2.start_pointwise()
    m2.run_pointwise()
    m2.resolve("apples", "Apples", "title-case wins")
    m2.put("apples", {"key": "apples", "price": 7})  # decision never saw this
    try:
        m2.switch()
    except StaleResolution as exc:
        print("\nconcurrent write invalidated the decision:", exc)

    m.adjudicate("apples", "apples", "lower-case row is the system of record")
    print("after adjudicate: lookup('apples') =", m.lookup("apples"))
    print("  verify:", m.verify().ok)


def path_c() -> None:
    banner("PATH C - rollback is a pin flip, not a restore")
    path = os.path.join(tempfile.mkdtemp(), "c.db")
    m = Migration.create(path, "raw", "lower", RECORDS)
    m.start_pointwise()
    m.run_pointwise()
    m.resolve("apples", "Apples", "title case")
    m.switch()
    m.put("pears", {"key": "pears", "price": 11})
    m.put("New", {"key": "New", "price": 6})
    m.rollback()
    print("state:", m.state, "| accepting rule:", m.accepting_rule.name)
    print("  'Apples' and 'apples' are distinct again:",
          m.lookup("Apples"), m.lookup("apples"))
    print("  writes made after the switch are not lost:",
          m.lookup("New"))


if __name__ == "__main__":
    path_a()
    path_b()
    path_c()
    print("\nDone. No operation above merged two values; every ambiguity raised.")

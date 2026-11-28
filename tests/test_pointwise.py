"""Pointwise overlap path: writes keep flowing, ambiguity is deferred loudly."""

from __future__ import annotations

import threading
import unittest

from indexmig import CollisionError, Incomplete, StaleResolution
from indexmig.engine import POINTWISE

from .support import MigrationTest, finish_pointwise, rec


class PointwisePathTest(MigrationTest):
    def test_scan_alone_produces_the_same_index(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2), "C": rec("C", 3)})
        finish_pointwise(m)
        self.assertEqual(m.state, POINTWISE)
        report = m.switch()
        self.assertEqual(report.rows, 3)
        self.assertEqual(report.delta_writes, 0)
        self.assertTrue(m.verify().ok)

    def test_write_after_cursor_is_caught_by_delta(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2), "c": rec("c", 3)}, chunk=1)
        m.start_pointwise()
        m.step_pointwise()          # scans 'a'
        m.put("a", rec("a", 100))   # cursor already passed 'a'
        m.put("z", rec("z", 26))    # brand-new key
        m.run_pointwise()
        report = m.switch()
        self.assertGreaterEqual(report.delta_writes, 2)
        self.assertEqual(m.lookup("a"), rec("a", 100))
        self.assertEqual(m.lookup("z"), rec("z", 26))
        self.assertTrue(m.verify().ok)

    def test_delete_after_cursor_wins_over_stale_scan_row(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2)}, chunk=1)
        m.start_pointwise()
        m.step_pointwise()          # stages 'a'
        m.delete("a")               # after its row was staged
        m.run_pointwise()
        m.switch()
        self.assertEqual(m.lookup("a"), {})
        self.assertNotIn(("a", "a"), m.list_keys())
        self.assertTrue(m.verify().ok)

    def test_write_before_mark_is_not_double_applied(self):
        # The bundle mark is taken when pointwise starts. Writes before it are
        # covered by the scan; the delta must not re-add them at a stale version.
        m = self.build({"a": rec("a", 1)})
        m.put("a", rec("a", 2))     # before mark; this is the current version
        finish_pointwise(m)
        m.switch()
        self.assertEqual(m.lookup("a"), rec("a", 2))
        self.assertTrue(m.verify().ok)

    def test_unresolved_collision_refused_by_default(self):
        m = self.build({"Alpha": rec("Alpha"), "alpha": rec("alpha")})
        finish_pointwise(m)
        with self.assertRaises(CollisionError):
            m.switch()
        self.assertEqual(m.state, POINTWISE)

    def test_concurrent_write_to_loser_invalidates_decision(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2), "x": rec("x")})
        finish_pointwise(m)
        m.resolve("alpha", "Alpha", "title case")
        m.put("alpha", rec("alpha", 3))   # decision never saw this version
        with self.assertRaises(StaleResolution):
            m.switch()
        self.assertEqual(m.state, POINTWISE)

    def test_new_member_invalidates_decision(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2), "x": rec("x")})
        finish_pointwise(m)
        m.resolve("alpha", "Alpha", "title case")
        m.put("ALPHA", rec("ALPHA", 3))   # a third member normalises to 'alpha'
        with self.assertRaises(StaleResolution):
            m.switch()

    def test_delete_of_loser_does_not_invalidate_decision(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2)})
        finish_pointwise(m)
        m.resolve("alpha", "Alpha", "title case")
        m.delete("alpha")                 # group shrinks; nothing is lost
        m.switch()
        self.assertEqual(m.lookup("alpha"), rec("Alpha", 1))
        self.assertFalse(m.verify().missing)

    def test_deferred_group_switch_materialises_every_row(self):
        m = self.build({"Peach": rec("Peach", 1), "PEACH": rec("PEACH", 2), "plum": rec("plum", 3)})
        finish_pointwise(m)
        report = m.switch(on_unresolved="keep_all")
        self.assertEqual(report.deferred_groups, [("peach", ["PEACH", "Peach"])])
        self.assertEqual(report.resolved_groups, [])
        self.assertEqual(
            sorted((r.new_key, r.old_key) for r in m.catalog.idx_all(1)),
            [("peach", "PEACH"), ("peach", "Peach"), ("plum", "plum")],
        )
        with self.assertRaises(CollisionError):
            m.lookup("peach")

    def test_adjudicate_after_switch_resolves_and_blocks_revival(self):
        m = self.build({"Peach": rec("Peach", 1), "PEACH": rec("PEACH", 2)})
        finish_pointwise(m)
        m.switch(on_unresolved="keep_all")
        m.adjudicate("peach", "Peach", "legacy casing wins")
        self.assertEqual(m.lookup("peach"), rec("Peach", 1))
        with self.assertRaises(CollisionError):
            m.put("PEACH", rec("PEACH", 9))
        report = m.verify()
        self.assertTrue(report.ok)
        self.assertEqual(report.intentionally_dropped, ["PEACH"])

    def test_writes_land_on_both_generations_after_switch(self):
        m = self.build({"a": rec("a", 1)})
        finish_pointwise(m)
        m.switch()
        m.put("Alpha", rec("Alpha", 5))
        m.put("beta", rec("beta", 6))
        self.assertEqual(m.lookup("alpha"), rec("Alpha", 5))
        # generation 0 uses the raw rule and remains readable
        self.assertEqual(m.catalog.idx_lookup(0, "Alpha")[0].payload, rec("Alpha", 5))
        self.assertEqual(m.catalog.idx_lookup(0, "alpha"), [])

    def test_rollback_returns_to_old_rule_without_losing_writes(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2), "z": rec("z", 0)})
        finish_pointwise(m)
        m.resolve("alpha", "Alpha", "title case")
        m.switch()
        m.put("z", rec("z", 42))
        m.put("Beta", rec("Beta", 7))
        m.rollback()
        self.assertEqual(m.accepting_generation, 0)
        self.assertEqual(m.lookup("Alpha"), rec("Alpha", 1))
        self.assertEqual(m.lookup("alpha"), rec("alpha", 2))
        self.assertEqual(m.lookup("Beta"), rec("Beta", 7))   # written during the switch window
        self.assertEqual(m.lookup("z"), rec("z", 42))
        self.assertTrue(m.verify(0).ok)

    def test_rollback_then_new_attempt_does_not_reuse_old_index(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2)})
        finish_pointwise(m)
        m.switch()
        m.put("c", rec("c", 3))
        m.rollback()
        # The abandoned generation 1 rows must be gone so a second attempt
        # cannot blend them into a fresh index.
        self.assertEqual(m.catalog.idx_all(1), [])
        finish_pointwise(m)
        report = m.switch(generation=1)
        self.assertEqual(report.rows, 3)
        self.assertEqual(m.list_keys(), [("a", "a"), ("b", "b"), ("c", "c")])
        self.assertTrue(m.verify().ok)

    def test_verify_flags_a_hole_instead_of_hiding_it(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2)})
        m.catalog.idx_upsert(0, "a", "a", rec("a", 1), 1)
        m.catalog.idx_delete(0, "b")   # simulate a lost row
        report = m.verify(0)
        self.assertFalse(report.ok)
        self.assertEqual(report.missing, ["b"])

    def test_switch_refuses_to_publish_a_hole(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2)})
        finish_pointwise(m)
        # Remove a staged row behind the engine's back, simulating a lost bundle.
        with m.catalog._tx() as c:  # noqa: SLF001 - test seam
            c.execute("DELETE FROM stage WHERE old_key = 'b'")
        with self.assertRaises(Incomplete):
            m.switch()


class ConcurrencyTest(MigrationTest):
    def test_many_writers_during_scan_are_all_accounted_for(self):
        m = self.build({"seed": rec("seed")}, chunk=1)
        errors: list[BaseException] = []

        def writer(worker: int) -> None:
            for i in range(50):
                key = f"w{worker}-{i}"
                try:
                    m.put(key, rec(key, i))
                    if i % 4 == 0:
                        m.delete(f"w{worker}-{i - 1}")
                except Exception as exc:  # noqa: BLE001 - collected for assertion
                    errors.append(exc)

        threads = [threading.Thread(target=writer, args=(w,)) for w in range(4)]
        for thread in threads:
            thread.start()
        m.start_pointwise()
        while not m.pending_bundle().ready:
            m.step_pointwise()
        for thread in threads:
            thread.join()
        report = m.switch()
        self.assertEqual(errors, [])
        self.assertTrue(m.verify().ok)
        self.assertEqual(report.records, report.rows)

    def test_writers_during_switch_are_ordered_or_rejected(self):
        m = self.build({"a": rec("a")}, chunk=1)
        finish_pointwise(m)
        accepted = []
        rejected = []

        def writer() -> None:
            for i in range(40):
                key = f"x{i}"
                try:
                    m.put(key, rec(key, i))
                    accepted.append(key)
                except Exception as exc:  # noqa: BLE001
                    rejected.append(exc)

        thread = threading.Thread(target=writer)
        thread.start()
        m.switch()
        thread.join()
        report = m.verify()
        self.assertEqual(rejected, [])
        self.assertTrue(report.ok)
        for key in accepted:
            self.assertEqual(m.get(key), rec(key, int(key[1:])))


if __name__ == "__main__":
    unittest.main()

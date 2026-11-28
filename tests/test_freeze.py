"""Freeze-then-swap path: safety rests on the stop-write window being real."""

from __future__ import annotations

import unittest

from indexmig import CollisionError, Migration, NotReady, WritesFrozen
from indexmig.engine import COPY_READY, COPYING, FINALISED, SWITCHED

from .support import MigrationTest, finish_copy, rec


class FreezePathTest(MigrationTest):
    def test_no_collision_is_a_clean_switch(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2), "c": rec("c", 3)})
        finish_copy(m)
        self.assertEqual(m.state, COPY_READY)
        report = m.switch()
        self.assertEqual(report.state, SWITCHED)
        self.assertEqual(report.rows, 3)
        self.assertEqual(report.delta_writes, 0)
        self.assertEqual(m.list_keys(), [("a", "a"), ("b", "b"), ("c", "c")])
        self.assertTrue(m.verify().ok)

    def test_write_during_freeze_is_rejected(self):
        m = self.build({"a": rec("a")})
        m.freeze_copy()
        self.assertEqual(m.state, COPYING)
        with self.assertRaises(WritesFrozen):
            m.put("b", rec("b"))
        with self.assertRaises(WritesFrozen):
            m.delete("a")

    def test_unresolved_collision_refuses_to_switch(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2), "beta": rec("beta")})
        finish_copy(m)
        with self.assertRaises(CollisionError) as ctx:
            m.switch()
        self.assertEqual(ctx.exception.new_key, "alpha")
        self.assertEqual(ctx.exception.old_keys, {"Alpha", "alpha"})
        # Nothing was published and the engine did not advance.
        self.assertEqual(m.state, COPY_READY)
        self.assertEqual(m.accepting_generation, 0)

    def test_resolution_keeps_exactly_one_value(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2)})
        finish_copy(m)
        m.resolve("alpha", "Alpha", "title case is canonical")
        report = m.switch()
        self.assertEqual(report.resolved_groups, [("alpha", "Alpha")])
        self.assertEqual(m.lookup("alpha"), rec("Alpha", 1))
        self.assertEqual(m.list_keys(), [("alpha", "Alpha")])
        self.assertEqual(m.catalog.count_records(), 2)  # loser is not deleted
        self.assertEqual(m.verify().intentionally_dropped, ["alpha"])
        self.assertTrue(m.verify().ok)

    def test_write_to_dropped_key_is_rejected_not_revived(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2)})
        finish_copy(m)
        m.resolve("alpha", "Alpha", "title case")
        m.switch()
        for key in ("alpha", "ALPHA", "aLpHa"):
            with self.assertRaises(CollisionError):
                m.put(key, rec(key, 9))
        self.assertEqual(m.lookup("alpha"), rec("Alpha", 1))

    def test_resolution_for_unknown_member_is_rejected(self):
        m = self.build({"Alpha": rec("Alpha"), "alpha": rec("alpha")})
        finish_copy(m)
        with self.assertRaises(KeyError):
            m.resolve("alpha", "not-in-group", "typo")

    def test_switch_before_scan_finishes_is_refused(self):
        m = self.build({"a": rec("a"), "b": rec("b"), "c": rec("c")}, chunk=1)
        m.freeze_copy()
        m.step_copy()
        with self.assertRaises(NotReady):
            m.switch()
        self.assertEqual(m.state, COPYING)

    def test_freeze_is_exclusive_checked_not_assumed(self):
        m = self.build({"a": rec("a")})
        m.freeze_copy()
        m.run_copy()
        # Simulate a writer bypassing the API (a different process, a bug, a
        # replica reconnecting). The switch must notice the trail moved.
        m.catalog.commit_write("shadow", "put", rec("shadow"), reflected_in=None)
        with self.assertRaises(WritesFrozen):
            m.switch()
        self.assertEqual(m.state, COPY_READY)

    def test_freeze_refused_unless_live(self):
        m = self.build({"a": rec("a")})
        m.start_pointwise()
        with self.assertRaises(NotReady):
            m.freeze_copy()

    def test_partial_scan_resumes(self):
        records = {f"k{i}": rec(f"k{i}") for i in range(5)}
        m = self.build(records, chunk=2)
        m.freeze_copy()
        first = m.step_copy()
        self.assertEqual(first["scanned"], 2)
        self.assertEqual(first["remaining"], 1)
        self.assertEqual(m.step_copy()["scanned"], 2)
        third = m.step_copy()
        self.assertEqual(third["scanned"], 1)
        self.assertTrue(m.pending_bundle().ready)
        report = m.switch()
        self.assertEqual(report.rows, 5)
        self.assertTrue(m.verify().ok)

    def test_reopened_engine_resumes_the_same_phase(self):
        m = self.build({"a": rec("a"), "b": rec("b"), "c": rec("c")}, chunk=1)
        m.freeze_copy()
        m.step_copy()
        m.close()
        reopened = Migration.reopen(self.path, "raw", "lower")
        self.assertEqual(reopened.state, COPYING)
        reopened.run_copy()
        report = reopened.switch()
        self.assertEqual(report.rows, 3)
        self.assertTrue(reopened.verify().ok)

    def test_finalise_drops_old_generation_and_keeps_accepting(self):
        m = self.build({"a": rec("a")})
        finish_copy(m)
        m.switch()
        m.finalise()
        self.assertEqual(m.state, FINALISED)
        self.assertEqual(m.live_generations, [1])
        seq = m.put("b", rec("b"))
        self.assertGreater(seq, 0)
        self.assertEqual(m.lookup("b"), rec("b"))
        with self.assertRaises(NotReady):
            m.rollback()


if __name__ == "__main__":
    unittest.main()

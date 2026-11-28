"""Crash/reopen behaviour and the invariants that must survive a restart."""

from __future__ import annotations

import unittest

from indexmig import Migration

from .support import MigrationTest, finish_pointwise, rec


class RecoveryTest(MigrationTest):
    def test_recover_restages_a_lost_pointwise_row(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2)})
        m.start_pointwise()
        m.run_pointwise()
        m.put("c", rec("c", 3))
        # Lose the staged rows as a crashed in-memory chunk would.
        with m.catalog._tx() as c:  # noqa: SLF001 - test seam
            c.execute("DELETE FROM stage")
        report = m.recover()
        self.assertGreaterEqual(report["repaired"], 2)  # 'b' and 'c'
        m.switch()
        self.assertEqual(m.lookup("c"), rec("c", 3))
        self.assertTrue(m.verify().ok)

    def test_reopen_in_switched_state_keeps_both_generations_writable(self):
        m = self.build({"a": rec("a", 1)})
        finish_pointwise(m)
        m.switch()
        m.close()

        reopened = Migration.reopen(self.path, "raw", "lower")
        self.assertEqual(reopened.live_generations, [0, 1])
        reopened.put("B", rec("B", 2))
        self.assertEqual(reopened.lookup("b"), rec("B", 2))
        self.assertEqual(reopened.catalog.idx_lookup(0, "B")[0].payload, rec("B", 2))
        reopened.finalise()
        self.assertEqual(reopened.live_generations, [1])

    def test_reopen_after_finalise_accepts_writes(self):
        m = self.build({"a": rec("a", 1)})
        finish_pointwise(m)
        m.switch()
        m.finalise()
        m.close()
        reopened = Migration.reopen(self.path, "raw", "lower")
        reopened.put("b", rec("b", 2))
        self.assertEqual(reopened.lookup("b"), rec("b", 2))
        self.assertTrue(reopened.verify().ok)

    def test_abandoned_generation_does_not_leak_into_a_second_attempt(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2)}, chunk=1)
        finish_pointwise(m)
        m.switch()
        m.put("c", rec("c", 3))
        m.rollback()
        self.assertEqual(m.live_generations, [0])
        self.assertEqual(m.catalog.idx_all(1), [])
        # A second attempt must rebuild generation 1 from scratch.
        finish_pointwise(m)
        report = m.switch()
        self.assertEqual(report.generation, 1)
        self.assertEqual(report.rows, 3)
        self.assertEqual(m.list_keys(), [("a", "a"), ("b", "b"), ("c", "c")])
        self.assertTrue(m.verify().ok)

    def test_trail_entries_are_claimed_exactly_once(self):
        m = self.build({"a": rec("a", 1)})
        m.start_pointwise()
        m.put("b", rec("b", 2))
        m.run_pointwise()
        m.switch()
        bundle = m.catalog.active_bundle("pointwise")
        self.assertIsNone(bundle)  # bundles deleted at switch
        # No unreflected rows are left behind that a later switch could apply.
        self.assertEqual(m.catalog.unreflected(), [])


if __name__ == "__main__":
    unittest.main()

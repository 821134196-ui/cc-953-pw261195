"""Read semantics: rules that merge keys must not merge values."""

from __future__ import annotations

import unittest

from indexmig import CollisionError
from indexmig.rules import LowerKeyRule, PrefixRule, RawKeyRule

from .support import MigrationTest, finish_copy, finish_pointwise, rec


class LookupTest(MigrationTest):
    def test_lookup_under_old_rule_is_exact(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2)})
        self.assertEqual(m.lookup("Alpha"), rec("Alpha", 1))
        self.assertEqual(m.lookup("alpha"), rec("alpha", 2))
        self.assertEqual(m.lookup("ALPHA"), {})

    def test_lookup_raises_for_a_deferred_group(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2)})
        finish_pointwise(m)
        m.switch(on_unresolved="keep_all")
        with self.assertRaises(CollisionError) as ctx:
            m.lookup("alpha")
        self.assertEqual(ctx.exception.old_keys, {"Alpha", "alpha"})

    def test_get_by_old_key_is_always_unambiguous(self):
        m = self.build({"Alpha": rec("Alpha", 1), "alpha": rec("alpha", 2)})
        finish_pointwise(m)
        m.switch(on_unresolved="keep_all")
        self.assertEqual(m.get("Alpha"), rec("Alpha", 1))
        self.assertEqual(m.get("alpha"), rec("alpha", 2))


class RangeTest(MigrationTest):
    def test_range_on_a_clean_rule(self):
        m = self.build({"a": rec("a", 1), "b": rec("b", 2), "c": rec("c", 3), "d": rec("d", 4)})
        finish_copy(m)
        m.switch()
        result = m.range("a", "c")
        self.assertEqual([e.new_key for e in result.entries], ["a", "b", "c"])
        self.assertEqual(result.merged_groups, [])

    def test_range_covering_a_merged_group_raises(self):
        m = self.build({"Apples": rec("Apples", 1), "apples": rec("apples", 2), "pears": rec("pears", 3)})
        finish_pointwise(m)
        m.switch(on_unresolved="keep_all")
        with self.assertRaises(CollisionError) as ctx:
            m.range("a", "p")
        self.assertEqual(ctx.exception.new_key, "apples")

    def test_range_boundary_on_the_merged_key_still_raises(self):
        # The ambiguity is at the bound itself, not only strictly inside it.
        m = self.build({"Apples": rec("Apples", 1), "apples": rec("apples", 2), "Zed": rec("Zed")})
        finish_pointwise(m)
        m.switch(on_unresolved="keep_all")
        with self.assertRaises(CollisionError):
            m.range("apples", "apples")

    def test_range_records_mode_tags_merged_rows(self):
        m = self.build({"Apples": rec("Apples", 1), "apples": rec("apples", 2), "pears": rec("pears", 3)})
        finish_pointwise(m)
        m.switch(on_unresolved="keep_all")
        result = m.range("a", "pears", mode="records")
        self.assertEqual(
            [(e.new_key, e.old_key, e.merged) for e in result.entries],
            [("apples", "Apples", True), ("apples", "apples", True), ("pears", "pears", False)],
        )
        self.assertEqual([g.new_key for g in result.merged_groups], ["apples"])

    def test_range_ignores_groups_outside_the_bounds(self):
        m = self.build({"Apples": rec("Apples"), "apples": rec("apples"), "zebra": rec("zebra")})
        finish_pointwise(m)
        m.switch(on_unresolved="keep_all")
        result = m.range("z", "zz")
        self.assertEqual([(e.new_key, e.old_key) for e in result.entries], [("zebra", "zebra")])

    def test_prefix_rule_creates_large_groups(self):
        records = {
            "apple": rec("apple", 1),
            "apricot": rec("apricot", 2),
            "apartment": rec("apartment", 3),
            "banana": rec("banana", 4),
        }
        m = self.build(records, old="raw", new="prefix2")
        finish_copy(m)
        report = m.switch(on_unresolved="keep_all")
        self.assertEqual(report.deferred_groups, [("ap", ["apartment", "apple", "apricot"])])
        with self.assertRaises(CollisionError):
            m.lookup("ap")
        self.assertEqual(m.lookup("ba"), rec("banana", 4))

    def test_reversed_bounds_are_a_caller_error(self):
        m = self.build({"a": rec("a")})
        with self.assertRaises(ValueError):
            m.range("z", "a")

    def test_range_uses_the_new_rule_order_not_raw_strings(self):
        # Case folding changes equality, not relative order here, but whitespace
        # folding in LowerKeyRule.order must be applied to both key and bounds.
        m = self.build({"a  b": rec("a  b"), "abc": rec("abc")})
        finish_pointwise(m)
        m.switch()
        result = m.range("a b", "abc")
        self.assertEqual([e.new_key for e in result.entries], ["a  b", "abc"])


class RuleTest(unittest.TestCase):
    def test_rules_are_pure(self):
        data = rec("  Apple  ", 1)
        lower = LowerKeyRule()
        self.assertEqual(lower.key(data), "apple")
        self.assertEqual(lower.order("  A  B "), "a b")
        self.assertEqual(PrefixRule().key(data), "ap")
        self.assertEqual(RawKeyRule().key({"key": "X"}), "X")

    def test_lower_rule_groups_previously_distinct_keys(self):
        lower = LowerKeyRule()
        self.assertNotEqual(RawKeyRule().key(rec("A")), RawKeyRule().key(rec("a")))
        self.assertEqual(lower.key(rec("A")), lower.key(rec("a")))


if __name__ == "__main__":
    unittest.main()

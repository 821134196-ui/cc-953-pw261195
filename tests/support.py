"""Shared helpers for the migrator tests."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indexmig import Migration  # noqa: E402


class MigrationTest(unittest.TestCase):
    """Base class providing a throwaway catalog per test."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._dir.name, "catalog.db")

    def tearDown(self) -> None:
        self._dir.cleanup()

    def build(self, records, old="raw", new="lower", chunk=2) -> Migration:
        return Migration.create(self.path, old, new, records, chunk=chunk)

    def record(self, key, value=0, **extra):
        return {"key": key, "value": value, **extra}


def rec(key, value=0, **extra):
    return {"key": key, "value": value, **extra}


def finish_copy(migration: Migration):
    migration.freeze_copy()
    return migration.run_copy()


def finish_pointwise(migration: Migration):
    migration.start_pointwise()
    return migration.run_pointwise()

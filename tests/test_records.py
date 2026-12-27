"""Tests for the record manifest and file safety. No network or model is used."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import fetch_inputs


class RecordTests(unittest.TestCase):
    def test_inventory_is_disjoint(self):
        groups = fetch_inputs.inventory()
        self.assertEqual(groups.keys(), fetch_inputs.SNAPSHOTS.keys())
        all_paths = [path for records in groups.values() for path in records]
        self.assertEqual(len(all_paths), 1588)
        self.assertEqual(len(set(all_paths)), len(all_paths))
        self.assertEqual(sum(p.endswith(".npz") for p in all_paths), 1456)
        for records in groups.values():
            for digest in records.values():
                self.assertEqual(len(bytes.fromhex(digest)), 32)

    def test_existing_files_are_preserved(self):
        with TemporaryDirectory() as d, patch.object(fetch_inputs, "ROOT", Path(d).resolve()):
            path = fetch_inputs.ROOT / "example.npz"
            digest = hashlib.sha256(b"ok").hexdigest()
            self.assertFalse(fetch_inputs.present(path.name, digest))
            path.write_bytes(b"ok")
            self.assertTrue(fetch_inputs.present(path.name, digest))
            path.write_bytes(b"local changes")
            with self.assertRaises(ValueError):
                fetch_inputs.present(path.name, digest)
            self.assertEqual(path.read_bytes(), b"local changes")

    def test_refuses_symlinks(self):
        with TemporaryDirectory() as d, patch.object(fetch_inputs, "ROOT", Path(d).resolve()):
            base = fetch_inputs.ROOT
            try:
                (base / "link").symlink_to(base / "unrelated")
            except (NotImplementedError, OSError):
                self.skipTest("Symlink creation unavailable")
            with self.assertRaises(ValueError):
                fetch_inputs.present("link", "0" * 64)


if __name__ == "__main__":
    unittest.main()

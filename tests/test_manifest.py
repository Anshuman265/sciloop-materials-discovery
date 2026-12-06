"""CPU tests: launch-manifest input pinning."""
import shutil
import tempfile
import unittest
from pathlib import Path

from sciloop.config import load_config
from sciloop.manifest import hash_inputs, input_files, verify_inputs


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = load_config(root=self.tmp)
        for i, rel in enumerate(input_files(self.cfg)):
            p = self.tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"file {i}".encode())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_covers_every_input(self):
        files = input_files(self.cfg)
        self.assertEqual(len(files), 21)
        self.assertIn("ensemble/model_4.pt", files)
        self.assertIn("round_01_hybrid_revealed.csv", files)
        self.assertNotIn("round_01_greedy_selected.csv", files)

    def test_verify_accepts_pinned_and_rejects_changed(self):
        pinned = hash_inputs(self.cfg)
        verify_inputs(self.cfg, pinned, "random")
        (self.tmp / "ensemble" / "model_2.pt").write_bytes(b"changed")
        with self.assertRaises(RuntimeError):
            verify_inputs(self.cfg, pinned, "random")

    def test_unpinned_policy_file_refused(self):
        pinned = hash_inputs(self.cfg, policies=("random",))
        with self.assertRaises(RuntimeError):
            verify_inputs(self.cfg, pinned, "hybrid")


if __name__ == "__main__":
    unittest.main()

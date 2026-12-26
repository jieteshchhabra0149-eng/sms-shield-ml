import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from verify_results import ABS_TOLERANCE

ROOT = Path(__file__).resolve().parent


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.report = json.loads((ROOT / "results.json").read_text())
        self.candidate = self.directory / "candidate.json"

    def call_cli(self, script=ROOT / "verify_results.py", candidate=True):
        return subprocess.run(
            [sys.executable, str(script)] + ([str(self.candidate)] if candidate else []),
            capture_output=True, text=True, timeout=5,
        )

    def check_candidate(self, expected_exit, expected_output):
        self.candidate.write_text(json.dumps(self.report))
        proc = self.call_cli()
        self.assertEqual(proc.returncode, expected_exit, proc.stderr)
        self.assertIn(expected_output, proc.stdout + proc.stderr)
        return proc

    def test_frozen_integrity(self):
        proc = self.call_cli(candidate=False)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("integrity: OK", proc.stdout)

    def test_altered_frozen_refused(self):
        shutil.copy(ROOT / "verify_results.py", self.directory)
        (self.directory / "results.json").write_text("{}")
        proc = self.call_cli(script=self.directory / "verify_results.py", candidate=False)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("checksum mismatch", proc.stderr)

    def test_reformatted_report_matches(self):
        self.check_candidate(0, "reproduction match: OK")

    def test_rounding_tolerance(self):
        self.report["models"]["word"]["test_clean"]["macro_f1"] += ABS_TOLERANCE / 2
        self.check_candidate(0, "reproduction match: OK")

    def test_wrong_metric_rejected(self):
        self.report["models"]["word"]["test_clean"]["macro_f1"] += 0.001
        self.check_candidate(1, "Metric mismatch at results.models.word.test_clean.macro_f1")

    def test_wrong_count_rejected(self):
        self.report["split"]["train"]["groups"] += 1
        self.check_candidate(1, "Metadata/count mismatch at results.split.train.groups")

    def test_wrong_metadata_rejected_without_echo(self):
        self.report["dataset_sha256"] = "PRIVATE_SENTINEL"
        proc = self.check_candidate(1, "Metadata/count mismatch at results.dataset_sha256")
        self.assertNotIn("PRIVATE_SENTINEL", proc.stdout + proc.stderr)

    def test_unexpected_key_rejected_without_echo(self):
        self.report["PRIVATE_SENTINEL"] = "PRIVATE_TEXT"
        proc = self.check_candidate(1, "Aggregate schema mismatch at results")
        self.assertNotIn("PRIVATE_SENTINEL", proc.stdout + proc.stderr)
        self.assertNotIn("PRIVATE_TEXT", proc.stdout + proc.stderr)

    def test_bool_count_rejected(self):
        self.report["models"]["majority"]["test_clean"]["tp"] = False
        self.check_candidate(1, "Metadata/count mismatch at results.models.majority.test_clean.tp")

    def test_infinite_rejected(self):
        self.report["models"]["word"]["test_clean"]["macro_f1"] = float("inf")
        self.check_candidate(1, "Non-finite report value")

    def test_tiny_out_of_range_metric_rejected(self):
        self.report["models"]["majority"]["validation"]["spam_precision"] = -ABS_TOLERANCE / 2
        self.check_candidate(1, "Metric mismatch at results.models.majority.validation.spam_precision")

    def test_overflowing_json_number_rejected(self):
        self.report["models"]["word"]["test_clean"]["macro_f1"] = 0.54321
        self.candidate.write_text(json.dumps(self.report).replace("0.54321", "1e999"))
        proc = self.call_cli()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("Metric mismatch at results.models.word.test_clean.macro_f1", proc.stderr)

    def test_duplicate_keys_rejected(self):
        self.candidate.write_text('{"PRIVATE_KEY":1,"PRIVATE_KEY":2}')
        proc = self.call_cli()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("Duplicate report field", proc.stderr)
        self.assertNotIn("PRIVATE_KEY", proc.stderr)

    def test_oversize_report_rejected(self):
        self.candidate.write_bytes(b" " * 65537)
        proc = self.call_cli()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("size limit", proc.stderr)


if __name__ == "__main__":
    unittest.main()

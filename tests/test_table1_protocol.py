import csv
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class Table1ProtocolTest(unittest.TestCase):
    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "inkshield.table1", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_release_manifests_define_exact_paper_query_grid(self):
        result = self.command("validate")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("161 writers, 805 gallery images, 80 words, 12880 queries", result.stdout)

    def test_archived_summaries_reproduce_published_values(self):
        result = self.command("summarize", "--evaluation", "expected/archived", "--check-paper")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = list(csv.DictReader(result.stdout.splitlines()))
        self.assertEqual([row["method"] for row in rows], ["Clean", "InkShield"])
        self.assertEqual(rows[0]["resnet_top1_pct"], "13.20")
        self.assertEqual(rows[0]["fid"], "123.43")
        self.assertEqual(rows[1]["cer_pct"], "17.40")
        self.assertEqual(rows[1]["fid"], "137.17")

    def test_output_check_rejects_missing_queries(self):
        result = self.command("check-images", "--generated", "expected/archived", "--limit-writers", "2", "--limit-words", "2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected 4 query images", result.stderr)

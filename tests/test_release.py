"""Lightweight checks of the distribution. Use run.py for the full proof."""
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def launch(*args, optimized=False):
    cmd = [sys.executable, "-B", "-S"]
    if optimized:
        cmd.append("-O")
    return subprocess.run(
        [*cmd, str(ROOT / "run.py"), *args], cwd=ROOT / "tests",
        text=True, capture_output=True
    )


class ReleaseChecks(unittest.TestCase):
    def test_checksums(self):
        manifest = (DATA / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(manifest), 3)
        for entry in manifest:
            expected, name = entry.split()
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), expected)

    def test_published_quotient(self):
        rows = [tuple(map(int, s.split())) for s in (DATA / "residues.txt").read_text().splitlines()]
        self.assertEqual(len(rows), 32)
        self.assertEqual(rows[0], (67108471, 55217264))
        self.assertEqual(rows[-1], (67104031, 16067556))
        # Independent CRT calculation using the full product at once.
        modulus = math.prod(p for p, _ in rows)
        value = sum(r * (modulus // p) * pow(modulus // p, -1, p) for p, r in rows) % modulus
        denominator = 5 * 2**40 * (150**2 * 2**32)**2 * (30 * 2**32)**4
        self.assertGreater(modulus, 2**816)
        self.assertLess(value, 2**806)
        self.assertEqual(value // denominator**2, 25058419)

    def test_elementary_without_site_packages(self):
        result = launch("--elementary")
        self.assertEqual(result.returncode, 0, result.stderr)
        tangents = [s.split("min tangent >= ")[1] for s in result.stdout.splitlines()
                    if "min tangent >= " in s]
        self.assertEqual(tangents, ["1050/10^6", "312964/10^6", "4205/10^6", "788593/10^6"])
        self.assertIn("Elementary checks only", result.stdout)

    def test_quick_without_site_packages(self):
        result = launch("--quick")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("25058419", result.stdout)
        self.assertIn("Quick check only", result.stdout)
        self.assertNotIn("Exact certificate verified", result.stdout)

    def test_modified_log_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "SHA256SUMS").write_bytes((DATA / "SHA256SUMS").read_bytes())
            (folder / "residues.txt").write_text("0 0\n")
            result = launch("--quick", "--data", temp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256 mismatch", result.stderr)

    def test_modified_factor_is_rejected_before_compilation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "SHA256SUMS").write_bytes((DATA / "SHA256SUMS").read_bytes())
            for name in ("witness.npz", "square.npz"):
                (folder / name).write_bytes(b"invalid")
            result = launch("--data", temp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256 mismatch", result.stderr)
            self.assertNotIn("Exact certificate verified", result.stdout)

    def test_rebuild_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            result = launch("--rebuild", temp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)

    def test_disabled_assertions_are_rejected(self):
        result = launch("--elementary", optimized=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Assertions are required", result.stderr)


if __name__ == "__main__":
    unittest.main()

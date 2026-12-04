"""Source shipped to the airgap must be pure ASCII.

Files reach the airgapped Databricks workspace by clipboard paste through
Guacamole, which keeps only the low byte of each non-ASCII character
(U+2500 becomes a null byte, U+2827 becomes a quote). In string literals,
write such characters as \\uXXXX escapes; in comments and docstrings, use ASCII.
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = [
    *sorted((ROOT / "src" / "cipoc").rglob("*.py")),
    ROOT / "config" / "config.yaml",
    ROOT / "deploy" / "foundry_transforms" / "config.yaml",
]


class AsciiSourceTests(unittest.TestCase):
    def test_shipped_files_are_ascii(self):
        for path in SHIPPED:
            with self.subTest(path=str(path.relative_to(ROOT))):
                for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    bad = sorted({f"U+{ord(c):04X}" for c in line if ord(c) > 127})
                    self.assertFalse(bad, f"line {lineno}: {', '.join(bad)}")


if __name__ == "__main__":
    unittest.main()

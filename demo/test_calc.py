import sys
import unittest
from pathlib import Path

# Works from the repo root and from demo/.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calc import add, mul


class CalcTest(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_mul(self):
        self.assertEqual(mul(2, 3), 6)


if __name__ == "__main__":
    unittest.main()

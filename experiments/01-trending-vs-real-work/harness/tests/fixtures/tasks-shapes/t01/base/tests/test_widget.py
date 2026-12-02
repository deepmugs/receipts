"""Starting tests of the shapes fixture build task t01; the accepted change adds one."""

import unittest

from src.widget import total


class TotalTest(unittest.TestCase):
    def test_sums_values(self):
        self.assertEqual(total([1, 2, 3]), 6)

    def test_empty_list(self):
        self.assertEqual(total([]), 0)


if __name__ == "__main__":
    unittest.main()

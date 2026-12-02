"""Tests the accepted change of the shapes fixture build task t01 passed."""

import unittest

from src.widget import total


class TotalTest(unittest.TestCase):
    def test_sums_values(self):
        self.assertEqual(total([1, 2, 3]), 6)

    def test_empty_list(self):
        self.assertEqual(total([]), 0)

    def test_negative_values(self):
        self.assertEqual(total([-2, 5]), 3)


if __name__ == "__main__":
    unittest.main()

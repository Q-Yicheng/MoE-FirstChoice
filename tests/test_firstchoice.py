"""Regression tests for the public entry point. Run with python -m unittest discover -s tests."""
import unittest
from itertools import product

import numpy as np

from firstchoice import audit, example, repair
from paper.short.repair import repair_ids


class FirstChoiceTests(unittest.TestCase):
    def test_paper_examples(self):
        for key, counts in (("toy", (1, 0, 1)), ("tiny", (210, 131, 79)), ("olmoe", (53, 0, 53))):
            with self.subTest(key=key):
                first, ids, e = example(key)
                saved = ids.copy()
                old = audit(first, ids, experts=e)
                self.assertEqual((old.missed, old.forced, old.recoverable), counts)
                fixed = repair(first, ids, experts=e)
                new = audit(first, fixed, experts=e)
                np.testing.assert_array_equal(ids, saved)
                np.testing.assert_array_equal(new.loads, old.loads)
                np.testing.assert_array_equal(new.served, np.minimum(old.requests, old.loads))
                self.assertEqual(new.recoverable, 0)
                np.testing.assert_array_equal(repair(first, fixed, experts=e), fixed)

    def test_figure_one(self):
        first, ids, e = example("toy")
        np.testing.assert_array_equal(first, [2, 3])
        np.testing.assert_array_equal(np.sort(ids, axis=1), [[0, 1], [2, 3]])
        fixed = repair(first, ids, experts=e)
        np.testing.assert_array_equal(np.sort(fixed, axis=1), [[0, 2], [1, 3]])

    def test_arbitrary_dispatch_can_gain_two_in_one_step(self):
        f, ids = np.array([0, 1]), np.array([[1], [0]])
        self.assertEqual(audit(f, ids, experts=2).recoverable, 2)
        fixed, n = repair_ids(ids, f, 2)
        self.assertEqual(n, 1)
        self.assertEqual(audit(f, fixed, experts=2).missed, 0)

    def test_all_top_one_assignments_three_tokens(self):
        candidates = list(product(range(3), repeat=3))
        for f in candidates:
            for assignment in candidates:
                ids = np.array(assignment)[:, None]
                old = audit(f, ids, experts=3)
                best = min(sum(a != b for a, b in zip(f, target))
                           for target in candidates if sorted(target) == sorted(assignment))
                self.assertEqual(old.forced, best)
                fixed = repair(f, ids, experts=3)
                np.testing.assert_array_equal(np.sort(fixed.ravel()), np.sort(ids.ravel()))
                self.assertEqual(audit(f, fixed, experts=3).missed, best)

    def test_invalid_ids(self):
        for f, ids in [([0], [[1, 1]]), ([0], [[-1]]), ([0], [[3]]),
                       ([0.0], [[1]]), ([3], [[1]]), ([1], [[1.0]]),
                       ([], []), ([0, 1], [[0]]), ([0], [0])]:
            for operation in (audit, repair):
                with self.subTest(first=f, ids=ids, operation=operation.__name__):
                    with self.assertRaises(ValueError):
                        operation(f, ids, experts=3)


if __name__ == "__main__":
    unittest.main()

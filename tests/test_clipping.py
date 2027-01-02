import importlib.util
import unittest

if not importlib.util.find_spec("numpy"):
    raise unittest.SkipTest("Requires NumPy")

import numpy as np

HAVE = importlib.util.find_spec("scipy")
if HAVE:
    from tools import clipping


def can(radius=.05, height=.4, sides=48):
    """Side of a cylinder around the y axis."""
    a = np.linspace(0, 2*np.pi, sides, endpoint=False)
    v = np.concatenate([np.column_stack((radius*np.cos(a), 0*a+y, radius*np.sin(a))) for y in (-height/2, height/2)])
    k = np.arange(sides)
    n = (k+1) % sides
    return v, np.concatenate((np.column_stack((k, n, k+sides)), np.column_stack((n, n+sides, k+sides))))


CARD = np.array([[0., 1, 2]]).astype(int)


@unittest.skipUnless(HAVE, "Requires SciPy")
class Clipping(unittest.TestCase):
    def setUp(self):
        self.v, self.f = can()

    def still(self, *corners):
        rows, ever = clipping.sweep(lambda t: np.array(corners, float), lambda t: self.v, CARD, self.f, [0., 1.])
        return clipping.summary(rows, ever, CARD)

    def test_edge_through_with_all_ends_clear(self):
        r = self.still((-.2, 0, .01), (.2, 0, .01), (0, .01, .3))
        self.assertGreater(r["frames_crossing"], 0)
        self.assertGreater(r["worst_mm"], 10)

    def test_touching_is_not_crossing(self):
        r = self.still((-.2, 0, .05), (.2, 0, .05), (0, 0, .3))
        self.assertEqual((r["frames_crossing"], r["worst_mm"]), (0, 0))
        self.assertEqual(self.still((-.2, 0, .06), (.2, 0, .06), (0, 0, .3))["crossing_pairs"], 0)

    def test_a_fast_lock_between_two_frames(self):
        """A lock turns half round in one frame: outside at both ends, through the cylinder in between."""
        lock = np.array([[.1, 0, -.005], [.1, 0, .005], [.2, 0, 0]])
        def turn(t):
            a = np.pi*(t*30-.5)
            r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            return lock@r.T-[.12, 0, 0]
        frames = [0, 1/30]
        for t in frames:
            r = clipping.sweep(lambda _: turn(t), lambda _: self.v, CARD, self.f, [0., 1.])[1]
            self.assertFalse(r)
        rows, ever = clipping.sweep(turn, lambda t: self.v, CARD, self.f, frames)
        r = clipping.summary(rows, ever, CARD)
        self.assertTrue(r["only_between_frames"])
        self.assertGreater(r["longest_seconds"], .001)
        self.assertLess(r["longest_seconds"], 1/30)
        self.assertGreater(r["worst_mm"], 1)
        # The same with the fast part passing far away.
        rows, ever = clipping.sweep(lambda t: turn(t)+[0, 1, 0], lambda t: self.v, CARD, self.f, frames)
        self.assertFalse(ever)

    def test_designed_crossings_are_left_out(self):
        corners = np.array([(-.2, 0, .01), (.2, 0, .01), (0, .01, .3)])
        _, ever = clipping.sweep(lambda t: corners, lambda t: self.v, CARD, self.f, [0., 1.])
        _, again = clipping.sweep(lambda t: corners, lambda t: self.v, CARD, self.f, [0., 1.], allowed=ever)
        self.assertTrue(ever)
        self.assertFalse(again)

    def test_pairs_match_the_slow_way(self):
        r = np.random.default_rng(4)
        a, b = r.random((80, 3)), r.random((300, 3))
        x, y = a+r.random((80, 3))*.1, b+r.random((300, 3))*r.choice([.02, .5], (300, 1))
        slow = {(i, j) for i in range(80) for j in range(300) if (a[i] <= y[j]).all() and (x[i] >= b[j]).all()}
        self.assertEqual({tuple(p) for p in clipping.pairs(a, x, b, y).tolist()}, slow)


if __name__ == "__main__":
    unittest.main()

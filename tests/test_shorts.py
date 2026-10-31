"""Shorts: original <-> dub time through a flex plan, cutting the plan, and the framing filter."""
import unittest

from dubber import shorts

PLAN = [{"a": 0, "b": 10, "f": 1.2, "hold": 0.5}, {"a": 10, "b": 20, "f": 1.0, "hold": 0},
        {"a": 20, "b": 30, "f": 0.9, "hold": 0}]


class TimeTests(unittest.TestCase):
    def test_round_trip(self):
        for s in (0, 3.3, 9.99, 10, 15, 25, 30):
            self.assertAlmostEqual(shorts.to_source(PLAN, shorts.to_dub(PLAN, s)), s, places=3)

    def test_hold_maps_to_segment_end(self):
        self.assertEqual(shorts.to_dub(PLAN, 10), 12.5)             # 10 s at 1.2 plus the 0.5 s hold
        self.assertAlmostEqual(shorts.to_source(PLAN, 12.2), 10.0)   # inside the hold

    def test_no_plan_is_identity(self):
        self.assertEqual(shorts.to_dub(None, 7.5), 7.5)
        self.assertEqual(shorts.to_source([], 7.5), 7.5)

    def test_cut_plan(self):
        cut = shorts.cut_plan(PLAN, 5, 25)
        self.assertEqual([(p["a"], p["b"]) for p in cut], [(0, 5), (5, 15), (15, 20)])
        self.assertEqual(cut[0]["hold"], 0.5)           # the first segment's end is inside: its hold stays
        self.assertEqual(cut[2]["hold"], 0.0)
        # the cut plan lasts exactly the dub time between the two original times
        length = sum((p["b"] - p["a"]) * p["f"] + p["hold"] for p in cut)
        self.assertAlmostEqual(length, shorts.to_dub(PLAN, 25) - shorts.to_dub(PLAN, 5))


class FrameTests(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(shorts.frame_size(1440, 1080, "9:16"), (608, 1080))
        self.assertEqual(shorts.frame_size(1920, 1080, "1:1"), (1080, 1080))
        self.assertEqual(shorts.frame_size(1440, 1080, "16:9"), (1440, 810))
        self.assertEqual(shorts.frame_size(1441, 1081, None), (1440, 1080))

    def test_filter(self):
        fixed = shorts.frame_filter(1920, 1080, "9:16", [{"t": 0, "x": 0.3, "y": 0.5, "zoom": 1}], 25)
        self.assertTrue(fixed.startswith("crop=608:1080:"))
        self.assertNotIn("zoompan", fixed)
        zoomed = shorts.frame_filter(1920, 1080, "9:16", [{"t": 0}, {"t": 4, "zoom": 1.5}], 25)
        self.assertIn("zoompan", zoomed)
        self.assertIn("s=608x1080", zoomed)

    def test_keys_clamped(self):
        k = shorts.clean_keys([{"t": 5, "x": 2, "zoom": 9}, {"t": -1, "y": -3}])
        self.assertEqual([x["t"] for x in k], [0.0, 5.0])
        self.assertEqual((k[1]["x"], k[1]["zoom"], k[0]["y"]), (1.0, shorts.MAX_ZOOM, 0.0))


if __name__ == "__main__":
    unittest.main()

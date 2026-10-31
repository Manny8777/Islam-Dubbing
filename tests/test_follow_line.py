"""Which voices take each line's own audio into their sample (for its emotion): every engine, unless switched off."""
import unittest

from dubber import pipeline


class FollowLine(unittest.TestCase):
    def test_higgs_follows_unless_switched_off(self):
        self.assertTrue(pipeline.follows_line({"engine": "higgs"}))
        self.assertFalse(pipeline.follows_line({"engine": "higgs", "follow_line": False}))

    def test_every_engine_follows_by_default(self):
        for engine in ("chatterbox", "indextts", "fish", "omnivoice"):
            self.assertTrue(pipeline.follows_line({"engine": engine}), engine)
            self.assertFalse(pipeline.follows_line({"engine": engine, "follow_line": False}), engine)


if __name__ == "__main__":
    unittest.main()

"""Which voices take each line's own audio into their sample (for its emotion)."""
import unittest

from dubber import pipeline


class FollowLine(unittest.TestCase):
    def test_higgs_follows_unless_switched_off(self):
        self.assertTrue(pipeline.follows_line({"engine": "higgs"}))
        self.assertFalse(pipeline.follows_line({"engine": "higgs", "follow_line": False}))

    def test_chatterbox_follows_only_when_chosen(self):
        self.assertFalse(pipeline.follows_line({"engine": "chatterbox"}))
        self.assertTrue(pipeline.follows_line({"engine": "chatterbox", "follow_line": True, "line_only": True}))

    def test_other_engines_never(self):
        self.assertFalse(pipeline.follows_line({"engine": "indextts", "follow_line": True}))


if __name__ == "__main__":
    unittest.main()

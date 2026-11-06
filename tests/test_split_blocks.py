"""Sentence blocks longer than max_line_seconds are split at their longest pauses (job x_com_20261102-195659 line 5)."""
import unittest
from types import SimpleNamespace

from dubber.pipeline import split_long_block, join_split_sentences, _ends_sentence


def pieces(*spans):
    return [{"start": a, "end": b} for a, b in spans]


class SplitLongBlockTests(unittest.TestCase):
    def test_a_15_second_block_splits_at_its_longest_pauses(self):
        ps = pieces((27.18, 29.27), (30.03, 32.25), (32.46, 37.46), (38.25, 39.29), (39.79, 40.76), (41.19, 42.26))
        self.assertEqual([(p[0]["start"], p[-1]["end"]) for p in split_long_block(ps, 10)],
                         [(27.18, 29.27), (30.03, 37.46), (38.25, 42.26)])

    def test_a_short_block_or_single_piece_stays_whole(self):
        self.assertEqual(len(split_long_block(pieces((0, 4), (4.5, 9)), 10)), 1)
        self.assertEqual(len(split_long_block(pieces((0, 14)), 10)), 1)

    def test_no_part_under_a_second_when_another_pause_will_do(self):
        ps = pieces((0, 0.4), (1.4, 6), (6.3, 12))      # the widest pause would leave a 0.4 s part
        self.assertEqual([(p[0]["start"], p[-1]["end"]) for p in split_long_block(ps, 10)], [(0, 6), (6.3, 12)])


class MultilingualSentenceBoundaryTests(unittest.TestCase):
    def job(self, language, first, second):
        units = [{'id': i+1, 'start': i*5., 'end': i*5.+4., 'speaker': 'S1', 'ar': 'كلام عربي', 'en': text}
                 for i,text in enumerate((first,second))]
        return SimpleNamespace(data={'direction': 'ar-'+language, 'units': units}, units=units, save=lambda: None)

    def test_bangla_and_hindi_full_stops_keep_complete_sentences_separate(self):
        for lang, text in [('bn','আল্লাহর অনুগ্রহ ভুলে যেয়ো না।'), ('hi','अल्लाह को मत भूलो।')]:
            with self.subTest(language=lang):
                self.assertTrue(_ends_sentence(text))
                job=self.job(lang,text,text)
                self.assertFalse(join_split_sentences(job,log=lambda *_:None))
                self.assertEqual(len(job.data['units']),2)
        self.assertTrue(_ends_sentence('श्लोक समाप्त॥'))

    def test_thai_uses_source_boundaries_when_normal_sentences_have_no_full_stop(self):
        job=self.job('th','จงรำลึกถึงอัลลอฮ์','นี่คือการเดินทางของท่าน')
        self.assertFalse(join_split_sentences(job,log=lambda *_:None))
        self.assertEqual(len(job.data['units']),2)

    def test_incomplete_english_clauses_still_join(self):
        job=self.job('en','If you ask,','then listen carefully.')
        self.assertTrue(join_split_sentences(job,log=lambda *_:None))
        self.assertEqual(len(job.data['units']),1)


if __name__ == "__main__":
    unittest.main()

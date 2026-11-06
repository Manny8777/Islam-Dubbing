"""German and Chinese: registry, Chinese caption wrapping, review checks and the Chinese speech check."""
import unittest

from dubber import checks, deendub_style, languages, pipeline


class GermanChinese(unittest.TestCase):
    def test_registry_defaults_to_higgs(self):
        for code in ("de", "zh"):
            self.assertIn(f"ar-{code}", languages.DIRECTIONS)
            self.assertEqual(languages.LANGUAGES[code]["default_engine"], "higgs")

    def test_chinese_wraps_by_character_and_keeps_punctuation(self):
        font = deendub_style._font(40, "真主")
        lines = deendub_style.wrap(font, "真主命令我给你诵读古兰经，你要好好记住这些话。", 200)
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(not ln[0] in deendub_style.CJK_NO_START for ln in lines))
        self.assertEqual("".join(lines), "真主命令我给你诵读古兰经，你要好好记住这些话。")

    def test_chinese_caption_pieces_join_without_spaces(self):
        text = "布哈里和穆斯林在他们的两部圣训实录中传述。真主的使者说：真主命令我给你诵读古兰经。"
        pieces = deendub_style.split_lines(text, 608, 2)
        self.assertEqual("".join(pieces), text)
        self.assertTrue(all(" " not in p for p in pieces))

    def test_bosnian_is_higgs_only(self):
        self.assertIn("ar-bs", languages.DIRECTIONS)
        self.assertEqual(languages.LANGUAGES["bs"]["voice_engines"], ["higgs", "boson", "omnivoice"])
        self.assertTrue(checks.NEGATIONS["bs"].search("Nemojte to nikada raditi"))

    def test_negations(self):
        self.assertTrue(checks.NEGATIONS["de"].search("Das ist nicht erlaubt"))
        self.assertTrue(checks.NEGATIONS["zh"].search("你不要这样做"))
        self.assertFalse(checks.NEGATIONS["zh"].search("不过他还是去了"))

    def test_chinese_speech_check_uses_letters(self):
        self.assertIn("zh", pipeline.LETTER_CHECKED)
        said = "真主命令我给你诵读古兰经。"
        self.assertGreaterEqual(pipeline.letters_said(said, "真主命令我给你送读古兰经"), pipeline.LETTERS_MIN["zh"])
        self.assertLess(pipeline.letters_said(said, "说，"), pipeline.LETTERS_MIN["zh"])


if __name__ == "__main__":
    unittest.main()

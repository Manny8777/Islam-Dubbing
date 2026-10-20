"""Windows stand-in for nemo_text_processing's Normalizer (used by silma-tts).

The real package needs pynini, which has no Windows wheels. SILMA only calls
Normalizer(input_case, lang).normalize(text, ...) to verbalise text before TTS,
so this covers the part that matters for speech: numbers (incl. Arabic-Indic
digits, decimals, percentages) are spelled out with num2words; everything else
passes through unchanged.
"""
import re
from num2words import num2words

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NUM = re.compile(r"(?<![\w.])(\d+(?:[.,٫]\d+)?)(\s?%)?")


class Normalizer:
    def __init__(self, input_case="cased", lang="en", **kwargs):
        self.lang = "ar" if str(lang).startswith("ar") else "en"

    def _spell(self, m):
        num, pct = m.group(1), m.group(2)
        try:
            value = float(num.replace(",", ".").replace("٫", ".")) if re.search(r"[.,٫]", num) else int(num)
            words = num2words(value, lang=self.lang)
        except Exception:
            return m.group(0)
        if pct:
            words += " بالمئة" if self.lang == "ar" else " percent"
        return words

    def normalize(self, text, verbose=False, punct_pre_process=False, punct_post_process=False, **kwargs):
        return _NUM.sub(self._spell, text.translate(_ARABIC_INDIC))

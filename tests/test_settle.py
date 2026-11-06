"""Flagged lines are settled by the translation model (dubber/settle.py): it fixes the line or confirms it, the flags
it answered stop counting as needing attention, and length flags never need a person (the fit settles them)."""
import json
import types
import unittest

from dubber import settle


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def chat(self, model, system, user, temperature=None):
        self.calls.append(user)
        return json.dumps(self.answer)


def job_with(units):
    return types.SimpleNamespace(units=units, save=lambda: None)


S = types.SimpleNamespace(llm_model="claude-sonnet-5-5", temperature=None)


class SettleTests(unittest.TestCase):
    def test_length_flags_never_need_attention(self):
        u = {"en": "x", "ar": "y", "warnings": ["English long for 5.5s (146 chars), will be sped up or run late"]}
        self.assertEqual(settle.open_warnings(u), [])

    def test_a_lost_negation_is_corrected_and_settled(self):
        u = {"id": 1, "ar": "لا تفعل", "en": "Do it.", "warnings": ["NEGATION LOST: Arabic has 1 negation(s), English has none"]}
        llm = FakeLLM({"tgt": "Do not do it.", "src": "لا تفعل", "note": "Restored the negation."})
        n = settle.settle(job_with([u]), S, "Arabic", "English", lambda x: [], log=lambda *_: None, llm=llm)
        self.assertEqual((n, u["en"], u["en_before_settle"]), (1, "Do not do it.", "Do it."))
        self.assertEqual(settle.open_warnings(u), [])
        self.assertIn("Restored the negation", settle.note(u))

    def test_a_false_alarm_is_confirmed_and_stops_counting_until_the_text_changes(self):
        flag = "negation count: Arabic 2, English 1"
        u = {"id": 2, "ar": "ما لم يأت", "en": "Until he has not come.", "warnings": [flag]}
        llm = FakeLLM({"tgt": u["en"], "src": u["ar"], "note": "Both negations read as one in English."})
        settle.settle(job_with([u]), S, "Arabic", "English", lambda x: [flag], log=lambda *_: None, llm=llm)
        self.assertEqual(settle.open_warnings(u), [])
        self.assertEqual(settle.shown_warnings(u), [])
        u["en"] = "A person edited it."            # a later edit: the flag counts again
        self.assertEqual(settle.open_warnings(u), [flag])

    def test_an_unusable_answer_leaves_the_flags(self):
        flag = "term «الصلاة» should be: prayer"
        u = {"id": 3, "ar": "الصلاة", "en": "salat", "warnings": [flag]}
        settle.settle(job_with([u]), S, "Arabic", "English", lambda x: [flag], log=lambda *_: None, llm=FakeLLM({}))
        self.assertEqual(settle.open_warnings(u), [flag])

    def test_lines_without_open_flags_are_not_sent(self):
        u = {"id": 4, "ar": "x", "en": "y", "warnings": ["English long for 3.0s (90 chars), will be sped up or run late"]}
        llm = FakeLLM({"tgt": "z"})
        self.assertEqual(settle.settle(job_with([u]), S, "Arabic", "English", lambda x: [], log=lambda *_: None, llm=llm), 0)
        self.assertEqual(llm.calls, [])


if __name__ == "__main__":
    unittest.main()

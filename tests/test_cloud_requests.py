import json
import re
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from dubber import pipeline
from dubber.cloud_requests import ordered_requests
from dubber.config import Settings


class ConcurrentLLM:
    """Requires the four initial HTTP calls to overlap, then replies out of order."""
    def __init__(self, field='en', missing=None, failure=False):
        self.field, self.missing, self.failure = field, missing, failure
        self.lock = threading.Lock()
        self.gate = threading.Barrier(4)
        self.active = self.peak = 0
        self.calls = []

    def chat(self, model, system, user, *args):
        ids = [int(x) for x in re.findall(r'^(\d+)\.', user, re.M)]
        with self.lock:
            self.calls.append(ids)
            number = len(self.calls)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if number <= 4:
                self.gate.wait(timeout=3)
            time.sleep((121 - ids[0]) / 10000)
            if self.failure and ids[0] == 31:
                raise RuntimeError('Cloud request failed')
            reply = [{'id': i, self.field: f'نص مصحح {i}' if self.field == 'ar' else f'Translation {i}.'}
                     for i in reversed(ids) if not (i == self.missing and len(ids) > 1)]
            if ids[0] > 1:
                reply.append({'id': 1, self.field: 'Wrong batch must not overwrite line one'})
            return json.dumps(reply, ensure_ascii=False)
        finally:
            with self.lock:
                self.active -= 1


class CloudRequestTests(unittest.TestCase):
    def job(self, folder):
        job = pipeline.Job(folder)
        job.data = {'direction': 'ar-de', 'duration': 600., 'units': [
            {'id': i, 'speaker': 'S1', 'start': (i-1)*5., 'end': i*5.,
             'ar': f'كلام عربي {i}', 'ar_asr': f'كلام عربي {i}', 'en': ''} for i in range(1, 121)]}
        return job

    def settings(self):
        s = Settings()
        s.llm_model = s.proof_model = 'claude-sonnet-5-5'
        s.keep_dhikr = s.settle_flags = s.smart_blocks = False
        s.lines_per_request = 30
        return s

    def test_120_lines_translate_in_four_overlapping_requests_without_cross_batch_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            job, llm = self.job(folder), ConcurrentLLM()
            with patch.object(pipeline, 'gpu_for_llm'), patch.object(pipeline.ChatLLM, 'for_settings', return_value=llm):
                pipeline.translate(job, self.settings(), log=lambda *_: None)
            self.assertEqual(llm.peak, 4)
            self.assertEqual(len(llm.calls), 4)
            self.assertEqual([u['en'] for u in job.units], [f'Translation {i}.' for i in range(1, 121)])
            self.assertEqual(job.units[0]['ar'], 'كلام عربي 1')

    def test_missing_translation_retries_only_its_missing_line(self):
        with tempfile.TemporaryDirectory() as folder:
            job, llm = self.job(folder), ConcurrentLLM(missing=91)
            with patch.object(pipeline, 'gpu_for_llm'), patch.object(pipeline.ChatLLM, 'for_settings', return_value=llm):
                pipeline.translate(job, self.settings(), log=lambda *_: None)
            self.assertIn([91], llm.calls)
            self.assertEqual(len(llm.calls), 5)
            self.assertEqual(job.units[90]['en'], 'Translation 91.')

    def test_failed_request_does_not_partially_apply_other_translation_replies(self):
        with tempfile.TemporaryDirectory() as folder:
            job, llm = self.job(folder), ConcurrentLLM(failure=True)
            with patch.object(pipeline, 'gpu_for_llm'), patch.object(pipeline.ChatLLM, 'for_settings', return_value=llm):
                with self.assertRaisesRegex(RuntimeError, 'Cloud request failed'):
                    pipeline.translate(job, self.settings(), log=lambda *_: None)
            self.assertTrue(all(not u['en'] for u in job.units))

    def test_proofreading_has_four_parallel_calls_and_repairs_a_missing_reply_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            job, llm = self.job(folder), ConcurrentLLM(field='ar', missing=61)
            with patch.object(pipeline, 'gpu_for_llm'), patch.object(pipeline, 'second_opinion_cues', return_value=[]), \
                    patch.object(pipeline.ChatLLM, 'for_settings', return_value=llm):
                pipeline.proofread(job, self.settings(), log=lambda *_: None)
            self.assertEqual(llm.peak, 4)
            self.assertIn([61], llm.calls)
            self.assertEqual([u['ar'] for u in job.units], [f'نص مصحح {i}' for i in range(1, 121)])
            self.assertEqual(job.units[0]['ar_in'], 'كلام عربي 1')

    def test_local_models_remain_serial(self):
        thread_ids = []
        result = ordered_requests(lambda i: (thread_ids.append(threading.get_ident()), i)[1], range(8), 'local-model')
        self.assertEqual(result, list(range(8)))
        self.assertEqual(set(thread_ids), {threading.get_ident()})

    def test_large_timing_rewrites_are_bounded_and_keep_original_meaning_per_line(self):
        with tempfile.TemporaryDirectory() as folder:
            job, llm = self.job(folder), ConcurrentLLM()
            for u in job.units:
                u['en'] = f'Original meaning {u["id"]}.'
            with patch.object(pipeline, 'gpu_for_llm'), patch.object(pipeline.ChatLLM, 'for_settings', return_value=llm):
                pipeline.shorten(job, self.settings(), set(range(1, 121)), log=lambda *_: None)
            self.assertEqual(llm.peak, 4)
            self.assertEqual(len(llm.calls), 6)
            self.assertEqual(job.units[0]['en'], 'Translation 1.')
            self.assertEqual(job.units[0]['en_before_shorten'], 'Original meaning 1.')


if __name__ == '__main__':
    unittest.main()

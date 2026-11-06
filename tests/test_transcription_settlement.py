"""Both recognizers belong in the existing proofreading call; its model makes the final choice."""
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

from dubber import pipeline
from dubber.config import Settings


class TranscriptionSettlement(unittest.TestCase):
    def test_same_proofreading_request_has_both_transcripts_and_accepts_whisper_wording(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {'direction':'ar-en', 'asr_model':'cohere:test', 'duration':10., 'units':[
                {'id':1,'start':0.,'end':3.,'speaker':'S1','ar':'الزكاة واجبة','ar_asr':'الزكاة واجبة','en':''},
                {'id':2,'start':4.,'end':7.,'speaker':'S2','ar':'استغفر الله','ar_asr':'استغفر الله','en':''}]}
            job.path('work','asr.json').write_text(json.dumps({'segments':[
                {'start':0.,'end':3.,'text':'الزكاة واجبة'}]}),encoding='utf-8')
            job.path('work','asr_words.json').write_text(json.dumps({'segments':[
                {'start':0.,'end':3.,'text':'الصلاة واجبة'},
                {'start':4.,'end':7.,'text':'استغفر الله'}]}),encoding='utf-8')
            settings = Settings(smart_blocks=False,tashkeel=False,proofread_arabic=True,
                                proof_model='claude-sonnet-5-5',llm_model='claude-sonnet-5-5')
            with patch.object(pipeline,'gpu_for_llm'), patch.object(pipeline,'second_opinion_cues',return_value=[]), \
                    patch.object(pipeline.ChatLLM,'for_settings',return_value=Mock()), \
                    patch.object(pipeline,'_ask_json',return_value=[{'id':1,'ar':'الصلاة واجبة'},
                                                                {'id':2,'ar':'أستغفر الله'}]) as request:
                pipeline.proofread(job,settings,log=lambda *_:None)
            request.assert_called_once()
            system,user = request.call_args.args[2:4]
            self.assertIn('Neither recognizer is automatically preferred',system)
            self.assertNotIn('supporting evidence, not a replacement',system)
            self.assertIn('Cohere transcription: [0.00-3.00] الزكاة واجبة',user)
            self.assertIn('Whisper transcription: [0.00-3.00] الصلاة واجبة',user)
            self.assertIn('Cohere transcription: (no transcription for this span)',user)
            self.assertIn('Whisper transcription: [4.00-7.00] استغفر الله',user)
            self.assertIn('[S2]',user)
            self.assertEqual(job.units[0]['ar'],'الصلاة واجبة')
            self.assertEqual(job.units[0]['ar_asr'],'الزكاة واجبة')
            self.assertEqual(job.units[0]['transcription_settlement']['ar'],'الصلاة واجبة')
            self.assertEqual(job.units[1]['ar'],'أستغفر الله')

    def test_whisper_words_are_limited_to_the_requested_time_span(self):
        segments = [{'start':0.,'end':10.,'text':'before inside after','words':[
            {'word':'before','start':0.,'end':1.}, {'word':'inside','start':4.,'end':5.},
            {'word':'after','start':8.,'end':9.}]}]
        self.assertEqual(pipeline._transcription_context(segments,{'start':3.,'end':6.}),'[4.00-5.00] inside')


if __name__=='__main__':
    unittest.main()

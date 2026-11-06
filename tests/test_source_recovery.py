import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from dubber import engines, pipeline, source_recovery
from dubber.config import Settings


class SourceRecovery(unittest.TestCase):
    def test_empty_primary_and_a_short_whisper_only_reply_still_reach_proofreading(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            native = [{'word':'لا','start':1.,'end':1.3}]
            job.path('work','asr_words.json').write_text(json.dumps({'segments':[{'words':native}]}),encoding='utf-8')
            with patch.object(pipeline,'asr',side_effect=AssertionError('extra recognition')):
                pieces,labels = source_recovery.missing_speech(job,[],[],None,[(1.,1.3,'لا')],Settings(),lambda *_:None)
            self.assertEqual([p['text'] for p in pieces],['لا'])
            self.assertEqual(pieces[0]['asr_gap_evidence']['status'],'provisional_for_proofreading')

    def test_long_continuous_omission_is_split_and_fully_recovered(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            sf.write(job.path('work', 'audio16k.wav'), np.zeros(40 * 16000), 16000)
            native = [{'word':f'word{i}', 'start':3.+i*.3, 'end':3.+i*.3+.28} for i in range(110)]
            job.path('work', 'asr_words.json').write_text(json.dumps({'segments':[{'words':native}]}), encoding='utf-8')
            pieces = [{'start':0., 'end':2., 'text':'before', 'words':[{'word':'before','start':0.,'end':2.}]},
                      {'start':37., 'end':39., 'text':'after', 'words':[{'word':'after','start':37.,'end':39.}]}]
            words = [(w['start'], w['end'], w['word']) for w in native]
            fine = {'t':np.arange(0.,40.,.04), 'sim':np.ones((1000,1)), 'names':['S2']}
            with patch.object(pipeline, 'asr', return_value={'segments':[{'text':'Recovered speech.'}]}) as asr:
                result, labels = source_recovery.missing_speech(job, pieces, ['S1','S1'], fine, words, Settings(), lambda *_:None)
            recovered = [p for p in result if p.get('asr_gap_evidence')]
            self.assertGreater(len(recovered), 1)
            self.assertEqual(recovered[0]['start'], native[0]['start'])
            self.assertEqual(recovered[-1]['end'], native[-1]['end'])
            self.assertTrue(all(p['end']-p['start'] <= 9 for p in recovered))
            self.assertEqual(' '.join(p['asr_gap_evidence']['whisper'] for p in recovered),
                             ' '.join(w['word'] for w in native))
            self.assertTrue(all(label == 'S2' for p,label in zip(result,labels) if p.get('asr_gap_evidence')))
            asr.assert_not_called()
            self.assertTrue(all(p['asr_gap_evidence']['status']=='provisional_for_proofreading' for p in recovered))

    def test_whisper_only_phrase_is_provisional_without_an_extra_recognizer_call(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            sf.write(job.path('work','audio16k.wav'),np.zeros(160000),16000)
            native=[{'word':w,'start':t,'end':t+.35} for w,t in [('a',1.),('b',3.),('c',3.5),('d',4.),('e',6.)]]
            job.path('work','asr_words.json').write_text(json.dumps({'segments':[{'words':native}]}),encoding='utf-8')
            pieces=[{'start':1.,'end':1.35,'text':'a','words':[native[0]]},
                    {'start':6.,'end':6.35,'text':'e','words':[native[-1]]}]
            words=[(w['start'],w['end'],w['word']) for w in native]
            with patch.object(pipeline,'asr',return_value={'segments':[{'text':'b c d'}]}) as asr:
                result,labels=source_recovery.missing_speech(job,pieces,['S1','S1'],None,words,Settings(),lambda *_:None)
            self.assertEqual([p['text'] for p in result],['a','b c d','e'])
            self.assertEqual(labels,['S1']*3)
            asr.assert_not_called()
            self.assertEqual(result[1]['asr_gap_evidence']['primary_transcription'],'')
            with patch.object(pipeline,'asr',side_effect=AssertionError('cache ignored')):
                source_recovery.missing_speech(job,pieces,['S1','S1'],None,words,Settings(),lambda *_:None)

    def test_short_switch_needs_acoustic_and_context_agreement_and_cannot_change_other_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            job.path('work','audio16k.wav').write_bytes(b'local-audio')
            times=(np.arange(250)+.5)*.04
            fine={'source':'nemotron','names':['S1','S2'],'t':times,
                  'sim':np.array([[1.,.99 if t<2 else .01] for t in times])}
            pieces=[{'start':2.,'end':4.,'text':'before'}, {'start':4.,'end':4.8,'text':'fragment'},
                    {'start':4.8,'end':8.,'text':'after'}]
            response=MagicMock()
            response.json.return_value={'embeddings':[[1.,0.],[0.,1.],[.9,.1]]}
            with patch.object(engines,'ensure_sidecar',return_value='http://local'), \
                    patch('requests.post',return_value=response), patch.object(pipeline,'_ask_json',return_value=[
                        {'piece':2,'speaker':'S1','reason':'continues the sentence'}, {'piece':1,'speaker':'S2'}]):
                _,labels=source_recovery.short_speaker_switches(job,pieces,['S1','S2','S1'],fine,Settings(),lambda *_:None)
            self.assertEqual(labels,['S1','S1','S1'])
            response.json.return_value={'embeddings':[[1.,0.],[0.,1.],[.1,.9]]}
            with patch.object(engines,'ensure_sidecar',return_value='http://local'), \
                    patch('requests.post',return_value=response), patch.object(pipeline,'_ask_json',side_effect=AssertionError('no acoustic support')):
                _,labels=source_recovery.short_speaker_switches(job,pieces,['S1','S2','S1'],fine,Settings(),lambda *_:None)
            self.assertEqual(labels,['S1','S2','S1'])


if __name__=='__main__':
    unittest.main()

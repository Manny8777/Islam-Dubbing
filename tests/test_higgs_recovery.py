import io
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from dubber import pipeline
from dubber.config import Settings


class HiggsRecovery(unittest.TestCase):
    def test_runaway_line_reference_uses_fallback_without_four_identical_limit_retries(self):
        error = Mock(status_code=500, text='Higgs reached max_tokens before EOC')
        with patch('requests.post', return_value=error) as post:
            with self.assertRaisesRegex(RuntimeError, 'speaker sample'):
                pipeline._higgs('http://local', 'A short line.', 'ref.wav', '', 1, reference_fallback=True)
        self.assertEqual(post.call_count, 1)

    def test_generation_error_can_use_normal_speaker_sample_even_when_take_checks_are_off(self):
        vo=pipeline.Voicer.__new__(pipeline.Voicer)
        vo.s=SimpleNamespace(check_takes=False)
        vo.log=Mock()
        vo._take=Mock(side_effect=[RuntimeError('Higgs reached max_tokens'),b'complete audio'])
        unit={'id':53}
        voice={'engine':'higgs','voice':'clone','follow_line':True}
        self.assertEqual(vo._checked(unit,11,voice),b'complete audio')
        vo._take.assert_called_with(unit,1011,voice,None,plain=True)

    def test_generation_error_does_not_change_an_explicitly_selected_stock_voice(self):
        vo=pipeline.Voicer.__new__(pipeline.Voicer)
        vo.s=SimpleNamespace(check_takes=False)
        vo._take=Mock(side_effect=RuntimeError('failed'))
        with self.assertRaises(RuntimeError):
            vo._checked({'id':1},11,{'engine':'higgs','voice':'stock'})
        self.assertEqual(vo._take.call_count,1)

    def test_a_later_failure_saves_completed_takes_for_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            job.data={'source':'source.wav','direction':'ar-en','duration':4.,'units':[
                {'id':1,'speaker':'S1','start':0.,'end':1.,'ar':'الأول','en':'First.'},
                {'id':2,'speaker':'S1','start':2.,'end':3.,'ar':'الثاني','en':'Second.'}]}
            buf=io.BytesIO()
            sf.write(buf,np.zeros(24000),24000,format='WAV')
            vo=Mock(last_sim=None)
            vo.voice_of.return_value={'engine':'higgs','voice':'clone'}
            vo.key.return_value='key'
            vo.line.side_effect=[buf.getvalue(),RuntimeError('failed later')]
            settings=Settings();settings.keep_dhikr=False
            with patch.object(pipeline,'Voicer',return_value=vo):
                with self.assertRaises(RuntimeError):
                    pipeline.synthesize(job,settings,log=lambda *_:None)
            saved=pipeline.Job(directory)
            self.assertTrue((saved.dir/saved.units[0]['tts']['wav']).is_file())
            self.assertFalse(saved.units[1].get('tts'))


if __name__=='__main__':
    unittest.main()

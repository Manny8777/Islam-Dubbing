"""Recovery must bypass the speech gate, while normal requests retain VAD cuts."""
import ast
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np


class RecognizerVad(unittest.TestCase):
    def recognizer(self, batch):
        source = (Path(__file__).parents[1]/'services/speech/recognisers.py').read_text(encoding='utf-8')
        function = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='transcribe')
        runner = type('Runner', (), {})()
        if batch:
            runner.batch = Mock(side_effect=lambda clips,language:['speech']*len(clips))
        else:
            runner.text = Mock(return_value='speech')
        vad = Mock(return_value=[(1.,2.),(20.,21.)])
        namespace = {'SR':16000, 'load_audio':lambda _:np.zeros(26*16000), 'get':lambda _:runner,
                     'vad_chunks':vad, 'Cohere':type('Cohere', (), {})}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'recognisers.py','exec'),namespace)
        return namespace['transcribe'], vad

    def test_disabled_vad_covers_all_audio_in_bounded_chunks(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                transcribe,vad = self.recognizer(batch)
                result = transcribe('audio.wav','test:model',vad=False)
                vad.assert_not_called()
                self.assertEqual([(s['start'],s['end']) for s in result['segments']],[(0.,12.),(12.,24.),(24.,26.)])

    def test_enabled_vad_keeps_existing_cuts(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                transcribe,vad = self.recognizer(batch)
                result = transcribe('audio.wav','test:model')
                vad.assert_called_once()
                self.assertEqual([(s['start'],s['end']) for s in result['segments']],[(1.,2.),(20.,21.)])


if __name__=='__main__':
    unittest.main()

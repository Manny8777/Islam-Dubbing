"""Repeated Arabic formula alignment and contiguous audio must not create cumulative delay."""
import copy
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from dubber import pipeline
from dubber.config import Settings


class FormulaBoundaryTests(unittest.TestCase):
    def test_narration_padding_never_enters_an_excluded_recitation(self):
        piece={'start':0.,'end':5.,'text':'before verse after','words':[
            {'word':'before','start':1.8,'end':2.45},
            {'word':'verse','start':2.5,'end':3.4},
            {'word':'after','start':3.55,'end':4.} ]}
        before,after=pipeline._cut_out([piece],2.5,3.5)
        self.assertLessEqual(before['end'],2.5)
        self.assertGreaterEqual(after['start'],3.5)

    def test_fitting_retains_proofread_words_and_keeps_raw_asr_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            words=[{'word':word,'start':i*.4,'end':(i+1)*.4} for i,word in enumerate(['قبل','تقوم','قل','سبحان','الله'])]
            job.data={'direction':'ar-en','duration':2.,'pieces':[{'speaker':'S1','words':words}], 'units':[
                {'id':1,'start':0.,'end':2.,'speaker':'S1','ar':'قبل تنام قل سبحان الله',
                 'ar_asr':'قبل تقوم قل سبحان الله','en':'Before sleep, say {{سبحان الله|Glory be to Allah}}'}]}
            with patch.object(pipeline,'dhikr_span',return_value=(1.2,2.,1.,2.)), \
                    patch.object(pipeline,'word_lag',return_value=0.), \
                    patch.object(pipeline,'snap_to_pauses',side_effect=lambda j,a,b,**kw:(a,b)):
                pipeline.split_dhikr(job,log=lambda *_:None)
            narration=next(u for u in job.units if not u.get('keep_original'))
            self.assertIn('تنام',narration['ar'])
            self.assertNotIn('تقوم',narration['ar'])
            self.assertIn('تقوم',narration['ar_asr'])

    def test_attached_prefixes_match_the_first_repetition_instead_of_skipping_it(self):
        for prefix in ('ب', 'وب', 'فب', 'و', 'ف'):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as directory:
                job = pipeline.Job(directory)
                formula = 'لا إله إلا الله'
                words = []
                for n, start in enumerate((1., 3., 5.)):
                    for i, word in enumerate(formula.split()):
                        words.append({'word': (prefix if n == 0 and i == 0 else '') + word,
                                      'start':start+i*.2, 'end':start+(i+1)*.2})
                job.path('work','asr.json').write_text(json.dumps({'segments':[{'words':words}]}),encoding='utf-8')
                job.data = {'direction':'ar-en','duration':6.,'units':[
                    {'id':1,'start':0.,'end':6.,'speaker':'S1',
                     'ar':'قل '+prefix+formula+' ثم قل '+formula+' ثم قل '+formula,
                     'en':f'Say {{{{{formula}|There is no god but Allah}}}}, then say '
                          f'{{{{{formula}|There is no god but Allah}}}}, and then say '
                          f'{{{{{formula}|There is no god but Allah}}}}'}]}
                with patch.object(pipeline,'_line_words',side_effect=AssertionError('unnecessary ASR')), \
                        patch.object(pipeline,'word_lag',return_value=0.), \
                        patch.object(pipeline,'snap_to_pauses',side_effect=lambda j,a,b,**kw:(a,b)):
                    self.assertTrue(pipeline.split_dhikr(job,log=lambda *_:None))
                kept=[u for u in job.units if u.get('keep_original')]
                self.assertEqual(len(kept),3)
                self.assertEqual([u['start'] for u in kept],[1.,3.,5.])
                self.assertTrue(all(u['end']-u['start']>=.3 for u in job.units))

    def test_partial_alignment_does_not_squeeze_or_drop_a_full_phrase(self):
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            unit={'id':1,'start':0.,'end':2.05,'speaker':'S1','ar':'اذكر الله ثم قل الحمد لله',
                  'en':'Say {{الله|Allah}} before you sleep {{الحمد لله|Praise be to Allah}}'}
            job.data={'direction':'ar-en','duration':3.,'units':[copy.deepcopy(unit)]}
            with patch.object(pipeline,'dhikr_span',side_effect=[(1.,2.,0.,2.05),None]), \
                    patch.object(pipeline,'word_lag',return_value=0.), \
                    patch.object(pipeline,'snap_to_pauses',side_effect=lambda j,a,b,**kw:(a,b)):
                self.assertFalse(pipeline.split_dhikr(job,log=lambda *_:None))
            self.assertEqual(job.units,[unit])

    def test_preposition_matching_is_limited_to_the_initial_word(self):
        self.assertTrue(pipeline._same_word('بلا','لا',initial=True))
        self.assertFalse(pipeline._same_word('بلا','لا'))
        self.assertFalse(pipeline._same_word('بلاء','لا',initial=True))


class TrackBoundaryTests(unittest.TestCase):
    def test_overrun_tolerance_requires_real_silence(self):
        from types import SimpleNamespace
        first={'start':0.,'end':1.}
        touching=SimpleNamespace(units=[first,{'start':1.,'end':2.}],data={'duration':2.})
        pause=SimpleNamespace(units=[first,{'start':2.,'end':3.}],data={'duration':3.})
        self.assertEqual(pipeline._fit_overrun_tolerance(touching,first),.03)
        self.assertEqual(pipeline._fit_overrun_tolerance(pause,first),pipeline.FIT_LONG_S)

    def test_fitting_budget_accounts_for_accumulated_earlier_delay(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            job.data={'direction':'ar-en','duration':5.,'units':[
                {'id':i+1,'start':float(i),'end':float(i+1),'en':'Words.','ar':'كلام','tts':{'wav':'unused.wav'}}
                for i in range(5)]}
            settings=Settings(max_speedup=1.,enhance_voice=False)
            with patch.object(pipeline,'_read_line_audio',return_value=np.zeros(round(1.02*pipeline.SR))):
                rooms=pipeline._timing_rooms(job,settings)
            self.assertAlmostEqual(rooms[1],1.,places=3)
            self.assertAlmostEqual(rooms[3],.96,places=3)
            self.assertAlmostEqual(rooms[5],.92,places=3)

    def run_track(self,spans,lengths,originals=()):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        job=pipeline.Job(directory.name)
        duration=max(b for a,b in spans)
        job.data={'direction':'ar-en','duration':duration,'source':'source.mp4','units':[]}
        for i,((a,b),seconds) in enumerate(zip(spans,lengths)):
            path=job.path('tts',f'{i+1}.wav')
            signal=(.1*np.sin(np.arange(round(seconds*pipeline.SR))*2*np.pi*220/pipeline.SR)).astype(np.float32)
            sf.write(path,signal,pipeline.SR)
            job.units.append({'id':i+1,'speaker':'S1','start':a,'end':b,'ar':'كلام','en':'Words.',
                              'tts':{'wav':path.relative_to(job.dir).as_posix(),'original':i in originals}})
        settings=Settings(enhance_voice=False,follow_pauses=False,max_speedup=1.5)
        with patch.object(pipeline,'_read_line_audio',side_effect=lambda j,u,s:sf.read(j.dir/u['tts']['wav'],dtype='float32')[0]):
            units,total,tail=pipeline.build_track(job,settings)
        return job,units,total,tail

    def test_twelve_touching_clips_do_not_accumulate_twelve_artificial_pauses(self):
        spans=[(i*.5,(i+1)*.5) for i in range(12)]
        job,units,total,tail=self.run_track(spans,[.5]*12,originals=(1,3,5,7,9,11))
        self.assertEqual(tail,0.)
        self.assertAlmostEqual(sf.info(job.path('work','dub_track.wav')).duration,total,places=4)
        for unit in units:self.assertAlmostEqual(unit['place'],unit['start'],places=3)

    def test_real_source_pauses_stay_and_the_first_clip_starts_on_its_own_time(self):
        _,units,_,tail=self.run_track([(0.,.5),(.9,1.4),(2.,2.5)],[.5,.5,.5])
        self.assertEqual([u['place'] for u in units],[0.,.9,2.])
        self.assertEqual(tail,0.)

    def test_tempo_fitting_can_use_the_whole_contiguous_slot(self):
        _,units,_,tail=self.run_track([(0.,1.),(1.,2.)],[1.2,1.],originals=(1,))
        self.assertLessEqual(units[1]['place']-units[1]['start'],.01)
        self.assertLessEqual(tail,.01)

    def test_last_clip_within_source_duration_does_not_add_four_tenths_of_padding(self):
        _,units,_,tail=self.run_track([(0.,2.)],[1.9])
        self.assertEqual(units[0]['place'],0.)
        self.assertEqual(tail,0.)


if __name__=='__main__':unittest.main()

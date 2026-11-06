import ast
import asyncio
import io
import json
from pathlib import Path
import pathlib
import re
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException, UploadFile

from dubber import pipeline, render
from dubber.config import Settings


def wave(frequency, seconds=2., sr=24000):
    return .1*np.sin(2*np.pi*frequency*np.arange(int(sr*seconds))/sr)


class AudioProjects(unittest.TestCase):
    def test_stereo_background_retains_distinct_left_and_right_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            job.data={'source':'source.wav','background_source':'background.wav','direction':'ar-en','duration':2.,'units':[]}
            sf.write(job.dir/'background.wav',np.column_stack([wave(660),wave(880)]),24000)
            sf.write(job.path('work','dub_track.wav'),wave(440),24000)
            out=job.path('output','en','stereo-test');out.mkdir(parents=True,exist_ok=True)
            en,ar=out/'subs_en.srt',out/'subs_ar.srt'
            en.write_text('English subtitles',encoding='utf-8');ar.write_text('Arabic subtitles',encoding='utf-8')
            files=render.render_audio(job,Settings(),out,en,ar,2.)
            mixed,sr=sf.read(files[0],always_2d=True)
            self.assertEqual(mixed.shape[1],2)
            self.assertEqual(sf.info(files[1]).channels,1)
            self.assertAlmostEqual(len(mixed)/sr,2.,delta=.01)
            frequencies=np.fft.rfftfreq(len(mixed),1/sr)
            spectrum=np.abs(np.fft.rfft(mixed,axis=0))/len(mixed)*2
            amp=lambda hz,channel:spectrum[np.argmin(abs(frequencies-hz)),channel]
            for channel in (0,1):self.assertGreater(amp(440,channel),.09)
            self.assertGreater(amp(660,0),.08);self.assertLess(amp(660,1),.005)
            self.assertGreater(amp(880,1),.08);self.assertLess(amp(880,0),.005)

    def test_two_wavs_export_mixed_audio_vocals_and_srt_without_any_video_work(self):
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            job.data={'source':'source.wav','background_source':'background.wav','direction':'ar-en',
                      'duration':2.,'units':[]}
            sf.write(job.source,wave(220),24000)
            sf.write(job.dir/'background.wav',wave(660),24000)
            sf.write(job.path('work','dub_track.wav'),wave(440),24000)
            unit={'id':1,'speaker':'S1','start':0.,'end':2.,'place':0.,'dub_end':2.,'ar':'السلام عليكم','en':'Peace be upon you.'}
            job.data['units']=[unit]
            settings=Settings()
            settings.verse_captions=False
            settings.video_flex=True
            settings.burn_subtitles=True
            settings.end_card=True
            settings.keep_background=False  # supplied stem still means "mix these two files"
            settings.original_audio_db=0    # original vocal must never leak into the mix
            settings.fill_gaps=True
            with patch.object(render,'video_size',side_effect=AssertionError('video probe')), \
                    patch.object(render,'video_codec',side_effect=AssertionError('video encoding')), \
                    patch.object(render,'with_end_card',side_effect=AssertionError('video end card')):
                outputs=render.render(job,settings,[unit],2.,0.)
            self.assertEqual([p.name for p in outputs],['dub.wav','dubbed_vocals.wav','dub.mp3','subs_en.srt','subs_ar.srt'])
            self.assertEqual(list(job.dir.rglob('*.mp4')),[])
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(outputs[0])]))
            self.assertEqual([s['codec_type'] for s in info['streams']],['audio'])
            self.assertEqual(info['streams'][0]['sample_rate'],'48000')
            mixed,sr=sf.read(outputs[0])
            if mixed.ndim>1:mixed=mixed.mean(1)
            spectrum=np.abs(np.fft.rfft(mixed))/len(mixed)*2
            frequencies=np.fft.rfftfreq(len(mixed),1/sr)
            amplitude=lambda hz: spectrum[np.argmin(np.abs(frequencies-hz))]
            self.assertGreater(amplitude(440),.05)
            self.assertGreater(amplitude(660),.05)
            self.assertLess(amplitude(220),.005)
            self.assertAlmostEqual(len(mixed)/sr,2.,delta=.01)
            self.assertIn('Peace be upon you.',outputs[3].read_text(encoding='utf-8'))
            self.assertEqual({p.name for p in (job.dir/'final').iterdir()},
                             {'eng.wav','eng_vocals.wav','eng.mp3','eng.srt','ara.srt'})

    def test_audio_settings_preserve_timing_and_skip_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            job=pipeline.Job(directory)
            job.data={'source':'source.wav','direction':'ar-en','units':[]}
            settings=Settings()
            settings.video_flex=True
            settings.clean_audio=settings.clean_reference=True
            adapted=pipeline.for_direction(job,settings,validate_voices=False)
            self.assertFalse(adapted.video_flex)
            self.assertFalse(adapted.clean_audio)
            self.assertFalse(adapted.clean_reference)
            self.assertTrue(settings.video_flex)
            with patch.object(pipeline,'mdx_background',side_effect=AssertionError('unneeded separation')):
                pipeline.ensure_background(job,settings)

    def test_paired_upload_creates_one_project_and_keeps_roles_separate(self):
        source=(Path(__file__).parents[1]/'server.py').read_text(encoding='utf-8')
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.AsyncFunctionDef) and n.name=='create_job')
        node.decorator_list=[]
        module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline,'WORKSPACE',Path(directory)):
            start=Mock()
            namespace={'UploadFile':UploadFile,'File':lambda *a:None,'Form':lambda value:value,
                       'pathlib':pathlib,'re':re,'WORKSPACE':Path(directory),'Job':pipeline.Job,'pipeline':pipeline,
                       'HTTPException':HTTPException,'initial_caption_box':lambda job:None,'start_new_job':start,
                       'job_summary':lambda job:{'id':job.dir.name,**job.data}}
            exec(compile(module,'server.py','exec'),namespace)
            vocal=UploadFile(file=io.BytesIO(b'vocal bytes'),filename='lesson.wav')
            background=UploadFile(file=io.BytesIO(b'background bytes'),filename='music.wav')
            result=asyncio.run(namespace['create_job'](vocal,'ar-en',background))
            root=Path(directory)/result['id']
            self.assertEqual((root/'source.wav').read_bytes(),b'vocal bytes')
            self.assertEqual((root/'background.wav').read_bytes(),b'background bytes')
            self.assertEqual(result['media_type'],'audio')
            start.assert_called_once_with(result['id'])
            with self.assertRaises(HTTPException) as error:
                asyncio.run(namespace['create_job'](UploadFile(file=io.BytesIO(b''),filename='lesson.wav'),'ar-en',None))
            self.assertEqual(error.exception.status_code,400)


if __name__=='__main__':
    unittest.main()

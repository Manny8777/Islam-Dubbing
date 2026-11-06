"""Vocalised Arabic survives translation, review and the speech handoff; no API calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from dubber import languages, pipeline, settle
from dubber.arabic_terms import ARABIC_TERMS_TASK
from dubber.config import Settings

TEXT = 'We also have لَوْلَا and لَمَّا. We have mentioned the meaning of لَوْ.'


class Job:
    def __init__(self, directory, target='en'):
        self.dir = Path(directory)
        self.data = {'direction':'ar-'+target, 'duration':6, 'outputs':[], 'units':[
            {'id':26, 'speaker':'S1', 'start':0, 'end':6, 'ar':'وَعِنْدَنَا لَوْلَا، وَعِنْدَنَا لَمَّا، ذَكَرْنَا مَعْنَى لَوْ.', 'en':''}]}
    @property
    def units(self): return self.data['units']
    @property
    def source(self): return self.dir/'source.mp4'
    def path(self, *parts):
        path=self.dir.joinpath(*parts);path.parent.mkdir(parents=True,exist_ok=True);return path
    def save(self): pass


class ArabicTermsTests(unittest.TestCase):
    def test_every_translation_route_passes_the_rule_and_preserves_harakat_for_voice(self):
        for target in languages.LANGUAGES:
            if target=='ar': continue
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                job=Job(directory,target)
                settings=Settings(llm_model='claude-sonnet-5-5',keep_dhikr=False,settle_flags=False)
                with patch.object(pipeline,'gpu_for_llm'), patch.object(pipeline.ChatLLM,'for_settings',return_value=Mock()), patch.object(pipeline,'_ask_json',return_value=[{'id':26,'en':TEXT,'say':TEXT}]) as ask:
                    pipeline.translate(job,settings,log=lambda *_:None)
                self.assertIn(ARABIC_TERMS_TASK,ask.call_args.args[2])
                self.assertNotIn('terms in double quotes',ask.call_args.args[2])
                self.assertEqual(job.units[0]['en'],TEXT)
                self.assertEqual(pipeline.spoken_text(job.units[0]),TEXT)
                voice=pipeline.Voicer.__new__(pipeline.Voicer)
                self.assertEqual(voice.text_for(job.units[0],{'engine':'boson'})[0],TEXT)

    def test_the_fixed_rule_follows_custom_prompts_and_style_notes(self):
        settings=Settings(translation_prompt='My translation instructions',style_notes='My style')
        system=pipeline.system_prompt(settings,pipeline.TASK_LINES)
        self.assertTrue(system.startswith(settings.translation_prompt))
        self.assertTrue(system.endswith(ARABIC_TERMS_TASK))
        self.assertIn('My style',system)
        self.assertEqual(settings.translation_prompt,'My translation instructions')

    def test_a_word_discussion_is_not_original_voice_recitation(self):
        with tempfile.TemporaryDirectory() as directory:
            job=Job(directory);job.units[0].update(en=TEXT,say=TEXT,say_for=TEXT)
            pipeline.split_dhikr(job,log=lambda *_:None)
            self.assertEqual(len(job.units),1)
            self.assertFalse(job.units[0].get('keep_original',False))
            self.assertEqual(pipeline.spoken_text(job.units[0]),TEXT)

    def test_existing_take_check_accepts_the_expected_mixed_script_and_rejects_other_arabic(self):
        with tempfile.TemporaryDirectory() as directory:
            voice=pipeline.Voicer.__new__(pipeline.Voicer)
            voice.job=Job(directory);voice.sw=Mock();voice.log=lambda *_:None
            voice.sw.language.return_value=('ar',.99,.9)
            voice.sw.heard_as.return_value=TEXT
            self.assertTrue(voice.right_language(b'fixture-audio','en',TEXT))
            voice.sw.heard_as.return_value='هذا تسجيل عربي مختلف تماما'
            self.assertFalse(voice.right_language(b'fixture-audio','en',TEXT))

    def test_review_and_shorten_keep_the_rule(self):
        with tempfile.TemporaryDirectory() as directory:
            job=Job(directory);job.units[0].update(en=TEXT,warnings=['Check the quoted Arabic word'])
            settings=Settings(llm_model='claude-sonnet-5-5',keep_dhikr=False,settle_flags=False)
            client=Mock();client.chat.return_value=json.dumps({'src':job.units[0]['ar'],'tgt':TEXT,'note':'Arabic wording retained'},ensure_ascii=False)
            settle.settle(job,settings,'Arabic','English',lambda _:[],log=lambda *_:None,llm=client)
            self.assertIn(ARABIC_TERMS_TASK,client.chat.call_args.args[1])
            client.chat.return_value=json.dumps([{'id':26,'en':TEXT}],ensure_ascii=False)
            with patch.object(pipeline,'gpu_for_llm'),patch.object(pipeline.ChatLLM,'for_settings',return_value=client):
                pipeline.shorten(job,settings,[26],log=lambda *_:None)
            self.assertIn(ARABIC_TERMS_TASK,client.chat.call_args.args[1])
            self.assertEqual(job.units[0]['en'],TEXT)


if __name__=='__main__': unittest.main()

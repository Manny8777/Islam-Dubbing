"""Subscription auth boundaries, complete streams, credential rotation and no API fallback."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import parse_qs, urlparse

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from dubber import backends, cloud_requests, pipeline, subscriptions
from dubber.chatgpt_subscription import ChatGPTSubscription, AUTH, API, PLAN_SCOPE, PREFIX
from dubber.gemini_subscription import GeminiSubscription, MODEL


def response(value, status=200):
    result = MagicMock(status_code=status)
    result.json.return_value = value
    result.__enter__.return_value = result
    return result


class ChatGPTConnections(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.http = Mock()
        self.manager = ChatGPTSubscription(self.tmp.name, http=self.http)

    def seed(self, expired=False):
        state = {'host_id':'urn:uuid:host', 'active':'account', 'accounts':{'account':{
            'client_id':'oaiapp_TEST','subject':'USER_TEST','email':'test@example.invalid',
            'access_token':'ACCESS_TEST_TOKEN','refresh_token':'REFRESH_TEST_TOKEN','id_token':'ID_TEST_TOKEN',
            'expires_at':time.time()+(-5 if expired else 3600),'scopes':[PLAN_SCOPE]}}}
        with self.manager.store.lock:
            self.manager.store.write(state)

    def pending(self, account=None):
        self.manager.pending['STATE_TEST'] = {'state':'STATE_TEST','nonce':'NONCE_TEST','verifier':'VERIFIER_TEST',
            'expires':time.time()+600,'redirect_uri':'http://127.0.0.1:12345/auth/callback',
            'account':account,'generation':self.manager.generation}

    def tokens(self, scope=PLAN_SCOPE):
        return {'access_token':'ACCESS_NEW_TEST','refresh_token':'REFRESH_NEW_TEST',
                'id_token':'ID_NEW_TEST','expires_in':3600,'scope':scope}

    def test_native_loopback_pkce_and_stable_host_are_used(self):
        with patch('webbrowser.open') as browser:
            self.manager.start()
        query = parse_qs(urlparse(browser.call_args.args[0]).query)
        self.assertEqual(query['client_id'],['dynamic_agent_client'])
        self.assertEqual(query['resource'],[API])
        self.assertIn(PLAN_SCOPE,query['scope'][0])
        self.assertEqual(query['code_challenge_method'],['S256'])
        self.assertTrue(query['redirect_uri'][0].startswith('http://127.0.0.1:'))
        with self.manager.store.lock:
            self.assertEqual(self.manager.store.read()['host_id'],query['ext_agent_host_id'][0])
        self.manager.disconnect()

    def test_bad_state_and_changed_returning_client_never_exchange_a_code(self):
        self.pending({'client_id':'oaiapp_EXPECTED'})
        with self.assertRaises(ValueError):
            self.manager.complete('STATE_TEST',{'state':'WRONG','code':'CODE_TEST'})
        self.http.post.assert_not_called()
        with self.assertRaises(ValueError):
            self.manager.complete('STATE_TEST',{'state':'STATE_TEST','code':'CODE_TEST','client_id':'oaiapp_OTHER'})
        self.http.post.assert_not_called()

    def test_granted_plan_scope_and_verified_identity_are_required_before_activation(self):
        self.pending()
        self.http.post.return_value = response(self.tokens())
        with patch.object(self.manager,'_identity',return_value={'sub':'USER_TEST','email':'test@example.invalid'}):
            self.manager.complete('STATE_TEST',{'state':'STATE_TEST','code':'CODE_TEST','client_id':'oaiapp_NEW'})
        public = self.manager.status()
        self.assertTrue(public['connected'])
        self.assertNotIn('ACCESS_NEW_TEST',json.dumps(public))
        self.assertNotIn('REFRESH_NEW_TEST',json.dumps(public))
        self.assertEqual(self.http.post.call_args.kwargs['data']['client_id'],'oaiapp_NEW')
        self.assertEqual(self.http.post.call_args.kwargs['data']['code_verifier'],'VERIFIER_TEST')

    def test_missing_plan_permission_keeps_the_previous_account(self):
        self.seed()
        self.pending()
        self.http.post.return_value = response(self.tokens('openid email'))
        with patch.object(self.manager,'_identity',return_value={'sub':'OTHER_USER'}), self.assertRaises(ValueError):
            self.manager.complete('STATE_TEST',{'state':'STATE_TEST','code':'CODE_TEST','client_id':'oaiapp_OTHER'})
        self.assertEqual(self.manager.status()['active'],'account')

    def test_disconnect_cancels_an_authorization_already_exchanging_its_code(self):
        self.pending()
        self.http.post.side_effect = lambda *a,**kw:(self.manager.disconnect(),response(self.tokens()))[1]
        with patch.object(self.manager,'_identity',return_value={'sub':'USER_TEST'}), self.assertRaises(ValueError):
            self.manager.complete('STATE_TEST',{'state':'STATE_TEST','code':'CODE_TEST','client_id':'oaiapp_NEW'})
        self.assertFalse(self.manager.status()['connected'])

    def test_rotating_refresh_is_serialized_between_two_studio_instances(self):
        self.seed(expired=True)
        other = ChatGPTSubscription(self.tmp.name, http=self.http)
        self.http.post.return_value = response(self.tokens())
        with ThreadPoolExecutor(max_workers=2) as pool:
            a,b = [pool.submit(manager._token) for manager in (self.manager,other)]
            self.assertEqual(a.result(timeout=5),'ACCESS_NEW_TEST')
            self.assertEqual(b.result(timeout=5),'ACCESS_NEW_TEST')
        self.http.post.assert_called_once()
        with self.manager.store.lock:
            self.assertEqual(self.manager.store.read()['accounts']['account']['refresh_token'],'REFRESH_NEW_TEST')

    def test_sign_out_retains_registration_and_never_exposes_credentials(self):
        self.seed()
        self.http.get.return_value = response({'revocation_endpoint':AUTH+'/oauth/revoke'})
        self.http.post.return_value = response({})
        result = self.manager.disconnect()
        self.assertFalse(result['connected'])
        self.assertEqual(len(result['accounts']),1)
        with self.manager.store.lock:
            account = self.manager.store.read()['accounts']['account']
        self.assertEqual(account['client_id'],'oaiapp_TEST')
        self.assertTrue(all(field not in account for field in ('access_token','refresh_token','id_token')))

    def test_id_token_signature_nonce_issuer_and_audience_are_checked(self):
        private = rsa.generate_private_key(public_exponent=65537,key_size=2048)
        claims = {'iss':AUTH,'aud':'oaiapp_TEST','sub':'USER_TEST','iat':int(time.time()),
                  'exp':int(time.time()+60),'nonce':'NONCE_TEST'}
        self.http.get.return_value = response({'jwks_uri':AUTH+'/.well-known/jwks.json'})
        with patch('jwt.PyJWKClient') as jwks:
            jwks.return_value.get_signing_key_from_jwt.return_value = SimpleNamespace(key=private.public_key())
            token = jwt.encode(claims,private,algorithm='RS256')
            self.assertEqual(self.manager._identity(token,'oaiapp_TEST','NONCE_TEST')['sub'],'USER_TEST')
            for changed in ({'aud':'OTHER'},{'iss':'https://example.invalid'},{'nonce':'WRONG'},{'exp':1}):
                with self.subTest(changed=changed), self.assertRaises((ValueError,jwt.PyJWTError)):
                    self.manager._identity(jwt.encode({**claims,**changed},private,algorithm='RS256'),'oaiapp_TEST','NONCE_TEST')
            forged = rsa.generate_private_key(public_exponent=65537,key_size=2048)
            with self.assertRaises(jwt.InvalidSignatureError):
                self.manager._identity(jwt.encode(claims,forged,algorithm='RS256'),'oaiapp_TEST','NONCE_TEST')

    def stream(self, events):
        self.seed()
        self.manager.model_cache = (time.time(),{PREFIX+'test-model':'Test · ChatGPT subscription'})
        result = response({})
        result.iter_lines.return_value = [line for event in events for line in ('data: '+json.dumps(event,ensure_ascii=False),'')]
        self.http.post.return_value = result
        return result

    def test_only_completed_utf8_stream_is_success_and_prompts_use_supported_fields(self):
        result = self.stream([{'type':'response.output_text.delta','delta':'سلام'}, {'type':'response.completed'}])
        self.assertEqual(self.manager.chat(PREFIX+'test-model','PROOF_INSTRUCTIONS','SOURCE_TRANSCRIPT'),'سلام')
        body = self.http.post.call_args.kwargs['json']
        self.assertEqual(body,{'model':'test-model','instructions':'PROOF_INSTRUCTIONS',
            'input':[{'role':'user','content':'SOURCE_TRANSCRIPT'}],'store':False,'stream':True})
        self.assertEqual(result.encoding,'utf-8')

    def test_partial_or_failed_stream_never_returns_partial_text(self):
        for terminal in (None,'response.failed','response.incomplete'):
            events = [{'type':'response.output_text.delta','delta':'partial'}]
            if terminal:events.append({'type':terminal})
            self.stream(events)
            with self.subTest(terminal=terminal), self.assertRaises(RuntimeError):
                self.manager.chat(PREFIX+'test-model','instructions','source')


class GeminiConnections(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.gemini = GeminiSubscription(self.tmp.name, Path(self.tmp.name)/'install')

    def test_native_client_uses_isolated_google_sign_in_and_no_api_key_fallback(self):
        with patch.dict(os.environ,{'GEMINI_API_KEY':'API_TEST_VALUE','GOOGLE_API_KEY':'API_TEST_VALUE',
                                   'GOOGLE_GENAI_USE_VERTEXAI':'true','OPENAI_API_KEY':'API_TEST_VALUE'}):
            environment = self.gemini.environment()
            self.assertNotIn('GEMINI_API_KEY',environment)
            self.assertNotIn('GOOGLE_API_KEY',environment)
            self.assertNotIn('OPENAI_API_KEY',environment)
            self.assertNotIn('GOOGLE_GENAI_USE_VERTEXAI',environment)
            self.assertEqual(os.environ['GEMINI_API_KEY'],'API_TEST_VALUE')
        config = json.loads((self.gemini.home/'studio-settings.json').read_text())
        self.assertEqual(config['modelProvider'],'')
        self.assertEqual(config['toolPermission'],'strict')
        self.assertIn('command(*)',config['permissions']['deny'])
        self.assertIn('read_file(*)',config['permissions']['deny'])
        self.assertNotIn('GEMINI_CLI_HOME',environment)

    def test_request_goes_to_unmodified_cli_stdin_with_tool_policy_and_json_output(self):
        completed = SimpleNamespace(returncode=0,stdout=json.dumps({'event':'result','result':{'status':'SUCCESS','response':'STUDIO_READY'}}),stderr='')
        with patch.object(self.gemini,'command',return_value=['node','official-gemini.js']), \
                patch.object(self.gemini,'_model',return_value='gemini-test-high'), \
                patch('subprocess.run',return_value=completed) as run:
            self.gemini.check()
            self.assertEqual(self.gemini.chat('COHERE_AND_WHISPER_INSTRUCTIONS','SOURCE'),'STUDIO_READY')
        self.assertIn('SOURCE',run.call_args.kwargs['input'])
        self.assertIn('COHERE_AND_WHISPER_INSTRUCTIONS',run.call_args.kwargs['input'])
        self.assertIn('--settings',run.call_args.args[0])
        self.assertIn('--disable-slash-commands',run.call_args.args[0])
        self.assertIn('gemini-test-high',run.call_args.args[0])
        self.assertIn('--output-format',run.call_args.args[0])
        self.assertIn('--input-format',run.call_args.args[0])
        request = json.loads(run.call_args.kwargs['input'])
        self.assertEqual(request['event'],'user')
        self.assertIn('SOURCE',request['message']['content'])
        self.assertNotIn('SOURCE',run.call_args.args[0])
        self.assertTrue(self.gemini.status()['connected'])
        self.assertFalse(any('token' in p.name for p in self.gemini.home.iterdir()))

    def test_quota_error_does_not_escape_to_an_api_provider(self):
        self.gemini.environment()
        failed = SimpleNamespace(returncode=1,stdout='',stderr='429 quota exhausted')
        with patch.object(self.gemini,'command',return_value=['node','official-gemini.js']), \
                patch.object(self.gemini,'_model',return_value='gemini-test-high'), \
                patch('subprocess.run',return_value=failed) as run:
            with self.assertRaisesRegex(RuntimeError,'No API fallback|no API fallback'):
                self.gemini._run('instructions','source')
            run.assert_called_once()

    def test_disconnect_stops_studio_use_without_deleting_shared_google_credentials(self):
        self.gemini.environment()
        other = Path(self.tmp.name)/'other-account'
        other.mkdir()
        marker = other/'keep.txt';marker.write_text('unrelated')
        (self.gemini.home/'studio-connection.json').write_text('{"connected":true,"provider":"antigravity"}')
        provider = self.gemini.home/'provider-owned.txt';provider.write_text('keep')
        self.gemini.disconnect()
        self.assertTrue(marker.exists())
        self.assertTrue(provider.exists())
        self.assertFalse(self.gemini.status()['connected'])

    def test_native_model_discovery_selects_only_a_gemini_model(self):
        result = SimpleNamespace(returncode=0,stdout='claude-test\tClaude\ngemini-current-high\tGemini High\n',stderr='')
        self.gemini.environment()
        with patch.object(self.gemini,'command',return_value=['agy']), patch('subprocess.run',return_value=result):
            self.assertEqual(self.gemini._model(),'gemini-current-high')

    def test_connected_catalog_lists_account_models_and_caches_native_discovery(self):
        self.gemini.environment()
        output=SimpleNamespace(returncode=0,stdout='Fetching available models...\ngemini-current-high\tGemini High\ngemini-current-low\tGemini Low\nclaude-other\tOther\n',stderr='')
        with patch.object(self.gemini,'status',return_value={'connected':True}), \
                patch.object(self.gemini,'command',return_value=['agy']), patch('subprocess.run',return_value=output) as run:
            catalog=self.gemini.catalog()
            self.assertEqual(catalog,{'subscription:gemini/gemini-current-high':'Gemini High · Google subscription',
                                      'subscription:gemini/gemini-current-low':'Gemini Low · Google subscription'})
            self.assertEqual(self.gemini._model('gemini-current-low'),'gemini-current-low')
            self.assertEqual(self.gemini._model(),'gemini-current-high')
            run.assert_called_once()
            with self.assertRaisesRegex(RuntimeError,'not available'):
                self.gemini._model('gemini-unavailable-pro')

    def test_explicit_model_reaches_native_request_without_auto_substitution(self):
        self.gemini.environment()
        completed=SimpleNamespace(returncode=0,stdout='{"event":"result","result":{"status":"SUCCESS","response":"done"}}',stderr='')
        with patch.object(self.gemini,'command',return_value=['agy']), \
                patch.object(self.gemini,'_model',return_value='gemini-current-low') as selected, \
                patch('subprocess.run',return_value=completed) as run:
            self.assertEqual(self.gemini._run('instructions','source',model='gemini-current-low'),'done')
            selected.assert_called_once_with('gemini-current-low')
            args=run.call_args.args[0]
            self.assertEqual(args[args.index('--model')+1],'gemini-current-low')

    def test_failed_check_clears_ready_marker_and_reports_retired_client(self):
        self.gemini.environment()
        (self.gemini.home/'studio-connection.json').write_text('{"connected":true,"provider":"antigravity"}')
        failed = SimpleNamespace(returncode=1,stdout='',stderr='This client is no longer supported')
        with patch.object(self.gemini,'command',return_value=['agy']), \
                patch.object(self.gemini,'_model',return_value='gemini-test-high'), patch('subprocess.run',return_value=failed):
            with self.assertRaisesRegex(RuntimeError,'retired'):
                self.gemini.check()
        self.assertFalse(self.gemini.status()['connected'])
        self.assertIn('retired',self.gemini.status()['message'])

    def test_failed_envelope_cannot_be_used_as_completed_translation(self):
        failed = SimpleNamespace(returncode=0,stdout='{"event":"result","result":{"status":"ERROR","response":"partial"}}',stderr='')
        with patch.object(self.gemini,'command',return_value=['agy']), \
                patch.object(self.gemini,'_model',return_value='gemini-test-high'), patch('subprocess.run',return_value=failed):
            with self.assertRaises(RuntimeError):
                self.gemini._run('instructions','source')


class SubscriptionRouting(unittest.TestCase):
    def test_google_connection_never_mutates_chatgpt_cached_catalog(self):
        cached = {PREFIX+'test-model':'ChatGPT model'}
        with patch.object(subscriptions.chatgpt,'catalog',return_value=cached), \
                patch.object(subscriptions.gemini,'catalog',return_value={'subscription:gemini/gemini-test':'Gemini test'}), \
                patch.object(subscriptions.gemini,'status',return_value={'connected':True}):
            self.assertIn(MODEL,subscriptions.catalog())
            self.assertNotIn(MODEL,cached)

    def test_specific_google_models_route_to_the_subscription_adapter(self):
        with patch.object(subscriptions.gemini,'chat',return_value='done') as chat:
            model='subscription:gemini/gemini-current-low'
            self.assertTrue(subscriptions.is_subscription(model))
            self.assertEqual(subscriptions.chat(model,'instructions','source'),'done')
            chat.assert_called_once_with('instructions','source',model='gemini-current-low')

    def test_existing_proofreading_and_translation_use_the_selected_subscription(self):
        llm = backends.ChatLLM('http://local',google_key='GOOGLE_TEST_KEY',anthropic_key='ANTHROPIC_TEST_KEY')
        for model in (MODEL,PREFIX+'test-model'):
            with self.subTest(model=model), patch.object(subscriptions,'chat',return_value='FINAL_JSON') as chat, \
                    patch('requests.post',side_effect=AssertionError('API fallback')):
                self.assertEqual(llm.chat(model,'EXISTING_SYSTEM','COHERE_AND_WHISPER'), 'FINAL_JSON')
                chat.assert_called_once_with(model,'EXISTING_SYSTEM','COHERE_AND_WHISPER')
            self.assertFalse(pipeline.is_local(model))
            self.assertEqual(cloud_requests.workers_for(model),1)

    def test_connected_subscription_models_are_listed_without_an_api_key_or_local_server(self):
        llm = backends.ChatLLM('http://local')
        with patch.object(subscriptions,'catalog',return_value={MODEL:'Gemini subscription'}), \
                patch('requests.get',side_effect=backends.requests.ConnectionError):
            self.assertIn(MODEL,llm.models())


if __name__ == '__main__':
    unittest.main()

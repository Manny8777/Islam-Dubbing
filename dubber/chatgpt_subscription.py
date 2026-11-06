"""Official Sign in with ChatGPT: loopback PKCE and streamed Responses, never web-session tokens."""
import base64
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
import time
from urllib.parse import parse_qs, urlencode, urlparse
import uuid
import webbrowser

import jwt
import requests

from .private_state import PrivateState

AUTH = 'https://auth.openai.com'
API = 'https://api.openai.com/v1'
SCOPE = 'openid profile email offline_access resource.invoke chatgpt.tokens.use.direct'
PLAN_SCOPE = 'chatgpt.tokens.use.direct'
PREFIX = 'subscription:chatgpt/'


class ChatGPTSubscription:
    def __init__(self, root=None, http=None):
        self.store = PrivateState(root)
        self.http = http or requests.Session()
        self.pending = {}
        self.guard = threading.RLock()
        self.inference = threading.BoundedSemaphore(1)
        self.notice = ''
        self.model_cache = None
        self.generation = 0
        self.auth_inflight = 0

    def status(self):
        with self.store.lock:
            state = self.store.read()
        active = state.get('active')
        accounts = state.get('accounts', {})
        return {'connected': bool(accounts.get(active, {}).get('access_token')),
                'active': active, 'accounts': [{'id': key, 'label': f"{a.get('email') or a.get('name') or 'ChatGPT account'} · {key[:6]}",
                    'connected': bool(a.get('access_token'))} for key, a in accounts.items()],
                'pending': bool(self.pending or self.auth_inflight), 'message': self.notice}

    def start(self, account_id=None):
        with self.guard:
            if self.pending or self.auth_inflight:
                raise ValueError('Complete the current ChatGPT sign-in first.')
        with self.store.lock:
            state = self.store.read()
            state.setdefault('host_id', 'urn:uuid:'+str(uuid.uuid4()))
            account = state.get('accounts', {}).get(account_id) if account_id else None
            if account_id and account is None:
                raise ValueError('Select a saved ChatGPT account or add a new account.')
            self.store.write(state)
        verifier = secrets.token_urlsafe(48)
        pending = {'state': secrets.token_urlsafe(32), 'nonce': secrets.token_urlsafe(32), 'verifier': verifier,
                   'account': account, 'host_id': state['host_id'], 'expires': time.time()+600,
                   'generation':self.generation}
        manager = self

        class Callback(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # OAuth codes and callback URLs must never enter access logs.

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path != '/auth/callback':
                    self.send_error(404)
                    return
                query = parse_qs(parsed.query)
                try:
                    manager.complete(pending['state'], {k:v[0] for k,v in query.items() if len(v)==1})
                    message = 'ChatGPT connected. Return to the dubbing studio and choose a ChatGPT model.'
                    code = 200
                except (ValueError, RuntimeError, requests.RequestException, jwt.PyJWTError):
                    message = 'Sign-in was not completed. Return to Settings in the dubbing studio for details.'
                    code = 400
                self.send_response(code)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Security-Policy', "default-src 'none'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(('<!doctype html><title>Dubbing studio</title><p>'+message+'</p>').encode())

        listener = ThreadingHTTPServer(('127.0.0.1', 0), Callback)
        listener.timeout = .5
        pending['redirect_uri'] = f'http://127.0.0.1:{listener.server_port}/auth/callback'
        with self.guard:
            self.pending[pending['state']] = pending
        parameters = {'client_id': account['client_id'] if account else 'dynamic_agent_client',
                      'ext_agent_host_id': state['host_id'], 'response_type': 'code',
                      'redirect_uri': pending['redirect_uri'], 'scope': SCOPE, 'resource': API,
                      'state': pending['state'], 'nonce': pending['nonce'], 'code_challenge_method': 'S256',
                      'code_challenge': base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()}
        if account:
            if account.get('id_token'):
                parameters['id_token_hint'] = account['id_token']
        else:
            parameters['agent_name_hint'] = 'Islamic Talk Dubbing Studio'

        def listen():
            try:
                while time.time() < pending['expires']:
                    with self.guard:
                        if pending['state'] not in self.pending:
                            return
                    listener.handle_request()
            finally:
                listener.server_close()
                with self.guard:
                    if self.pending.pop(pending['state'], None):
                        self.notice = 'ChatGPT sign-in timed out. Try again.'
        threading.Thread(target=listen, daemon=True, name='chatgpt-sign-in').start()
        self.notice = 'Complete sign-in and allow plan usage in the browser.'
        webbrowser.open(AUTH+'/api/accounts/authorize?'+urlencode(parameters))
        return self.status()

    def _metadata(self):
        response = self.http.get(AUTH+'/.well-known/openid-configuration', timeout=15)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _auth_endpoint(url):
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.netloc != 'auth.openai.com':
            raise RuntimeError('OpenAI returned an unexpected authentication endpoint.')
        return url

    def _identity(self, token, client_id, nonce):
        endpoint = self._auth_endpoint(self._metadata()['jwks_uri'])
        key = jwt.PyJWKClient(endpoint).get_signing_key_from_jwt(token)
        identity = jwt.decode(token, key.key, algorithms=['RS256'], audience=client_id, issuer=AUTH,
                              options={'require':['exp','iat','sub','aud','iss','nonce']})
        if not hmac.compare_digest(str(identity.get('nonce', '')), nonce):
            raise ValueError('ChatGPT sign-in did not match this attempt.')
        return identity

    def complete(self, pending_id, query):
        with self.guard:
            pending = self.pending.get(pending_id)
            if not pending or time.time() > pending['expires'] or not hmac.compare_digest(query.get('state', ''), pending_id):
                raise ValueError('Invalid or expired ChatGPT sign-in.')
            self.pending.pop(pending_id)
            self.auth_inflight += 1
        try:
            if query.get('error'):
                raise ValueError('ChatGPT sign-in was declined. Allow plan usage to connect.')
            account = pending['account']
            client = query.get('client_id') or (account or {}).get('client_id')
            if not client or client == 'dynamic_agent_client' or (account and client != account['client_id']):
                raise ValueError('ChatGPT did not return the expected account registration.')
            if not query.get('code'):
                raise ValueError('ChatGPT did not return a sign-in code.')
            response = self.http.post(AUTH+'/api/accounts/oauth/token', data={
                'grant_type':'authorization_code', 'client_id':client, 'code':query['code'],
                'code_verifier':pending['verifier'], 'redirect_uri':pending['redirect_uri'], 'resource':API}, timeout=30)
            if response.status_code != 200:
                raise ValueError('ChatGPT could not finish sign-in. Please try again.')
            tokens = response.json()
            if not all(isinstance(tokens.get(field), str) and tokens[field] for field in ('access_token','refresh_token','id_token')):
                raise ValueError('ChatGPT did not return complete sign-in credentials. Please try again.')
            identity = self._identity(tokens['id_token'], client, pending['nonce'])
            if account and identity['sub'] != account['subject']:
                raise ValueError('This sign-in belongs to a different ChatGPT account. Use Add account.')
            scopes = tokens.get('scope', '').split()
            if PLAN_SCOPE not in scopes:
                raise ValueError('ChatGPT plan usage was not authorized. Sign in again and allow it.')
            record = {**tokens, 'scopes':scopes, 'client_id':client, 'subject':identity['sub'],
                      'email':identity.get('email', ''), 'name':identity.get('name', ''),
                      'expires_at':time.time()+int(tokens.get('expires_in', 3600))}
            key = hashlib.sha256((client+'|'+identity['sub']).encode()).hexdigest()[:24]
            with self.guard:
                if pending['generation'] != self.generation:
                    raise ValueError('This ChatGPT sign-in was cancelled.')
                with self.store.lock:
                    state = self.store.read()
                    state.setdefault('accounts', {})[key] = record
                    state['active'] = key
                    self.store.write(state)
            self.notice = 'ChatGPT connected. Choose a ChatGPT subscription model for proofreading or translation.'
            self.model_cache = None
        except (KeyError, ValueError, RuntimeError, requests.RequestException, jwt.PyJWTError) as error:
            self.notice = str(error) if isinstance(error, ValueError) else 'ChatGPT sign-in could not be validated. Try again.'
            raise ValueError(self.notice) from None
        finally:
            with self.guard:
                self.auth_inflight -= 1

    def select(self, account_id):
        with self.store.lock:
            state = self.store.read()
            account = state.get('accounts', {}).get(account_id)
            if not account or not account.get('access_token'):
                raise ValueError('Sign in to this ChatGPT account first.')
            state['active'] = account_id
            self.store.write(state)
        self.model_cache = None
        return self.status()

    def _token(self):
        with self.store.lock:
            state = self.store.read()
            account = state.get('accounts', {}).get(state.get('active'))
            if not account or not account.get('access_token'):
                raise RuntimeError('Connect ChatGPT in Settings → Services first.')
            if PLAN_SCOPE not in account.get('scopes', []):
                raise RuntimeError('Allow ChatGPT plan usage when signing in.')
            if account['expires_at'] <= time.time()+90:
                response = self.http.post(AUTH+'/api/accounts/oauth/token', data={
                    'grant_type':'refresh_token', 'client_id':account['client_id'],
                    'refresh_token':account.get('refresh_token', ''), 'resource':API}, timeout=30)
                if response.status_code != 200:
                    raise RuntimeError('ChatGPT session could not be refreshed. Sign in again; no API fallback was used.')
                tokens = response.json()
                if not isinstance(tokens.get('access_token'), str) or not tokens['access_token']:
                    raise RuntimeError('ChatGPT did not return a renewed session. Sign in again.')
                scopes = tokens.get('scope', ' '.join(account['scopes'])).split()
                if PLAN_SCOPE not in scopes:
                    raise RuntimeError('ChatGPT plan permission was removed. Sign in again.')
                account.update(tokens, scopes=scopes, expires_at=time.time()+int(tokens.get('expires_in', 3600)))
                self.store.write(state)
            return account['access_token']

    def catalog(self):
        if not self.status()['connected']:
            return {}
        if self.model_cache and time.time()-self.model_cache[0] < 300:
            return self.model_cache[1]
        try:
            response = self.http.get(API+'/models', headers={'Authorization':'Bearer '+self._token()}, timeout=15)
            if response.status_code != 200:
                raise RuntimeError('ChatGPT model list could not be loaded. Check your connection.')
            models = {PREFIX+m['slug']:m['display_name']+' · ChatGPT subscription'
                      for m in response.json().get('models', []) if m.get('visibility')=='list'}
            self.model_cache = (time.time(), models)
            return models
        except (requests.RequestException, RuntimeError, ValueError, KeyError, TypeError):
            self.notice = 'ChatGPT models could not be loaded. Sign in again or check your plan access.'
            return {}

    def chat(self, model, system, user):
        with self.inference:
            if model not in self.catalog():
                raise RuntimeError('This ChatGPT model is not available to the connected account. Refresh the model list.')
            body = {'model':model.removeprefix(PREFIX), 'instructions':system,
                    'input':[{'role':'user','content':user}], 'store':False, 'stream':True}
            try:
                with self.http.post(API+'/responses', json=body,
                        headers={'Authorization':'Bearer '+self._token()}, stream=True, timeout=(20, 1200)) as response:
                    if response.status_code != 200:
                        raise RuntimeError('ChatGPT subscription request was refused or its limit was reached. Check Settings → Services. No API fallback was used.')
                    response.encoding = 'utf-8'
                    parts, completed, event_lines = [], False, []
                    def accept(lines):
                        nonlocal completed
                        payload = '\n'.join(line[5:].lstrip() for line in lines if line.startswith('data:'))
                        if not payload or payload == '[DONE]':
                            return
                        event = json.loads(payload)
                        kind = event.get('type')
                        if kind == 'response.output_text.delta':
                            parts.append(event.get('delta', ''))
                        elif kind == 'response.completed':
                            completed = True
                        elif kind in ('response.failed','response.incomplete','error'):
                            raise RuntimeError('ChatGPT did not complete the request. Its plan limit may have been reached; no API fallback was used.')
                    for line in response.iter_lines(decode_unicode=True):
                        line = line.decode('utf-8') if isinstance(line, bytes) else line
                        if line:
                            event_lines.append(line)
                        elif event_lines:
                            accept(event_lines)
                            event_lines = []
                    if event_lines:
                        accept(event_lines)
                    if not completed or not ''.join(parts).strip():
                        raise RuntimeError('ChatGPT response was interrupted or empty. Please retry.')
                    return ''.join(parts)
            except requests.RequestException:
                raise RuntimeError('ChatGPT connection interrupted. No API fallback was used.') from None

    def disconnect(self, account_id=None):
        with self.guard:
            self.generation += 1
            self.pending.clear()
        confirmed = True
        with self.store.lock:
            state = self.store.read()
            key = account_id or state.get('active')
            account = state.get('accounts', {}).get(key)
            if account:
                if account.get('refresh_token'):
                    confirmed = False
                    try:
                        endpoint = self._auth_endpoint(self._metadata()['revocation_endpoint'])
                        for attempt in range(2):
                            response = self.http.post(endpoint, data={'token':account['refresh_token'],
                                'token_type_hint':'refresh_token','client_id':account['client_id']}, timeout=15)
                            if response.status_code == 200:
                                confirmed = True
                                break
                            if response.status_code < 500:
                                break
                            if not attempt:
                                time.sleep(.5)
                    except (requests.RequestException, RuntimeError, KeyError):
                        pass
                for field in ('access_token','refresh_token','id_token'):
                    account.pop(field, None)
                if state.get('active') == key:
                    state.pop('active', None)
                self.store.write(state)
        self.model_cache = None
        self.notice = 'Signed out of ChatGPT.' if confirmed else 'Signed out locally. Disconnect the studio in ChatGPT Settings too; remote sign-out could not be confirmed.'
        return self.status()

"""Subscription actions are local-only and return public status, never credentials."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi import Body, HTTPException, Request
from dubber import subscriptions


class SubscriptionRoutes(unittest.TestCase):
    def setUp(self):
        names = {'subscription_local_request','subscription_status','subscription_action'}
        tree = ast.parse((Path(__file__).parents[1]/'server.py').read_text(encoding='utf-8'))
        functions = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        for function in functions:function.decorator_list=[]
        self.namespace = {'Request':Request,'HTTPException':HTTPException,'Body':Body}
        exec(compile(ast.Module(body=functions,type_ignores=[]),'server.py','exec'),self.namespace)

    def request(self, host):
        return Request({'type':'http','client':(host,1234),'headers':[]})

    def test_network_clients_cannot_sign_in_switch_disconnect_or_read_accounts(self):
        for host in ('192.0.2.5','10.0.0.5'):
            with self.subTest(host=host), patch.object(subscriptions.chatgpt,'start') as start:
                with self.assertRaises(HTTPException) as error:
                    self.namespace['subscription_action']('chatgpt','connect',self.request(host),{})
                self.assertEqual(error.exception.status_code,403)
                start.assert_not_called()
                with self.assertRaises(HTTPException):
                    self.namespace['subscription_status'](self.request(host))

    def test_local_action_uses_provider_and_returns_only_public_status(self):
        public = {'chatgpt':{'connected':False},'gemini':{'connected':False}}
        with patch.object(subscriptions,'status',return_value=public), patch.object(subscriptions.chatgpt,'start') as start:
            result = self.namespace['subscription_action']('chatgpt','connect',self.request('127.0.0.1'),{'account_id':'account'})
            start.assert_called_once_with('account')
            self.assertEqual(result,public)

    def test_unknown_provider_and_action_cannot_reach_other_operations(self):
        with self.assertRaises(HTTPException) as error:
            self.namespace['subscription_action']('other','connect',self.request('127.0.0.1'),{})
        self.assertEqual(error.exception.status_code,404)


if __name__=='__main__':unittest.main()

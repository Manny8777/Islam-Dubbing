"""Subscription connections are separate from API-key routes and never fall back to paid API keys."""
from .chatgpt_subscription import ChatGPTSubscription, PREFIX
from .gemini_subscription import GeminiSubscription, MODEL, PREFIX as GEMINI_PREFIX

chatgpt = ChatGPTSubscription()
gemini = GeminiSubscription()


def is_subscription(model):
    return model == MODEL or (model or '').startswith((PREFIX,GEMINI_PREFIX))


def status():
    return {'chatgpt':chatgpt.status(), 'gemini':gemini.status()}


def catalog():
    models = dict(chatgpt.catalog())
    if gemini.status()['connected']:
        models.update(gemini.catalog())
        models[MODEL] = 'Gemini · Google subscription (Auto)'
    return models


def chat(model, system, user):
    if model == MODEL:
        return gemini.chat(system, user)
    if (model or '').startswith(GEMINI_PREFIX):
        return gemini.chat(system, user, model=model.removeprefix(GEMINI_PREFIX))
    if (model or '').startswith(PREFIX):
        return chatgpt.chat(model, system, user)
    raise ValueError('Unknown subscription model.')

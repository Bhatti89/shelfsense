"""
The small language model used by the ShelfSense copilot for open questions only, behind any
OpenAI-compatible endpoint. Address, model and key come from LLM_BASE_URL, LLM_MODEL and
LLM_API_KEY (environment, or ~/llm-gateway.env) of whoever runs the site; the key never leaves the server. No file, model busy or slow → None, and the caller
answers from the store data instead.
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request

ENV_FILE = os.path.join(os.path.expanduser('~'), 'llm-gateway.env')
TIMEOUT = 30
MAX_TOKENS = 700
PER_MINUTE = 20               # the gateway allows 30

_slots = threading.BoundedSemaphore(2)
_lock = threading.Lock()
_sent = []
_config = None


def config():
    global _config
    if os.environ.get('SHELFSENSE_AI') == '0':
        return None
    if _config is None:
        found = {}
        try:
            with open(ENV_FILE, encoding='utf-8') as f:
                for line in f:
                    name, eq, value = line.strip().partition('=')
                    if eq and not name.startswith('#'):
                        found[name.replace('export ', '').strip()] = value.strip().strip('"\'')
        except OSError:
            pass
        pick = lambda name: os.environ.get(name) or found.get(name)       # noqa: E731
        url, key, model = pick('LLM_BASE_URL'), pick('LLM_API_KEY'), pick('LLM_MODEL')
        _config = {'url': url.rstrip('/'), 'model': model, 'key': key} if url and key and model else {}
    return _config or None


def complete(messages, temperature=0.2, max_tokens=MAX_TOKENS, keep_cut=False):
    """The model's reply to an OpenAI-style message list, or None."""
    cfg = config()
    if not cfg:
        return None
    body = json.dumps({'model': cfg['model'], 'messages': messages, 'temperature': temperature,
                       'max_tokens': max_tokens}).encode()
    request = urllib.request.Request(cfg['url'] + '/chat/completions', data=body, headers={
        'Authorization': 'Bearer ' + cfg['key'], 'Content-Type': 'application/json'})
    now = time.time()
    with _lock:
        _sent[:] = [t for t in _sent if now - t < 60]
        if len(_sent) >= PER_MINUTE:
            return None
        _sent.append(now)
    if not _slots.acquire(timeout=8):
        return None
    try:
        for attempt in (1, 2):
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT) as res:
                    choice = json.load(res)['choices'][0]
                    reply = (choice['message'].get('content') or '').strip()
                    if choice.get('finish_reason') == 'length' and reply and not keep_cut:
                        whole = max(reply.rfind('. '), reply.rfind('.\n'), reply.rfind('\n'))
                        reply = reply[:whole + 1].strip() if whole > 150 else ''
                    return reply or None
            except urllib.error.HTTPError as e:
                if e.code in (429, 502, 503) and attempt == 1:
                    time.sleep(2)
                    continue
                return None
            except Exception:                     # noqa: BLE001 — timeout, refused, bad JSON
                return None
    finally:
        _slots.release()

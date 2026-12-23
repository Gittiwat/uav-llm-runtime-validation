"""Checks the OpenAI-SDK transport of LLMClient against a local mock server
(no network, no key, no cost). Needs the `openai` package (installed on the
experiment VM). Run from the package root:  python3 test/test_sdk_transport.py

Verifies: no hidden SDK retries (one HTTP request per attempt), transient 429
retried inside the deadline, 402 -> LLMAuthError, slow reply -> LLMTimeout with
a single request, persistent 500 -> LLMTransportError after 1 + 2 attempts,
served provider and reasoning tokens read from the response.
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from llm_orchestrator import llm_client as LC  # noqa: E402

PLAN = []          # list of (status, delay_s) consumed one per request
HITS = []
BODIES = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        BODIES.append(json.loads(self.rfile.read(n)))
        HITS.append(time.monotonic())
        status, delay = PLAN.pop(0) if PLAN else (200, 0)
        time.sleep(delay)
        body = {'id': 'gen-x', 'model': 'm/served', 'provider': 'MockProv',
                'object': 'chat.completion', 'created': 0,
                'choices': [{'index': 0, 'finish_reason': 'stop',
                             'message': {'role': 'assistant',
                                         'content': '{"assignments": []}'}}],
                'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7,
                          'cost': 1e-6, 'completion_tokens_details': {'reasoning_tokens': 0}}}
        if status == 'err200':          # D4: provider error relayed with HTTP 200
            body, status = {'error': {'message': 'upstream failed', 'code': 502}}, 200
        elif status == 'fin_err':
            body['choices'][0].update(finish_reason='error', message={'role': 'assistant',
                                                                      'content': ''})
            status = 200
        elif status != 200:
            body = {'error': {'message': f'mock {status}', 'code': status}}
        data = json.dumps(body).encode()
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    if not LC._HAVE_OPENAI:
        print('SKIP: openai package not installed')
        return
    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_address[1]}/v1'
    c = LC.LLMClient(url, 'k', 'm', provider={'require_parameters': True},
                     reasoning={'effort': 'low'}, max_tokens=64)
    assert c.transport == 'openai-sdk' and c._client.max_retries == 0

    def case(plan, timeout):
        PLAN[:] = list(plan)
        HITS.clear()
        try:
            return c.complete_json('S', 'U', timeout), None
        except Exception as e:  # noqa: BLE001
            return None, e

    (res, err) = case([(200, 0)], 5)
    data, info = res
    assert data == {'assignments': []} and info['served_provider'] == 'MockProv'
    assert info['reasoning_tokens'] == 0 and info['attempts'] == 1 and len(HITS) == 1
    b = BODIES[-1]
    assert b['temperature'] == 0.0 and b['max_tokens'] == 64
    assert b['provider'] == {'require_parameters': True} and b['reasoning'] == {'effort': 'low'}
    assert b['response_format'] == {'type': 'json_object'} and b['usage'] == {'include': True}

    (res, err) = case([(429, 0), (200, 0)], 10)
    assert err is None and res[1]['attempts'] == 2 and len(HITS) == 2

    (res, err) = case([(402, 0)], 10)
    assert isinstance(err, LC.LLMAuthError) and len(HITS) == 1, (err, HITS)

    t0 = time.monotonic()
    (res, err) = case([(200, 3.0)], 1.0)
    took = time.monotonic() - t0
    assert isinstance(err, LC.LLMTimeout) and len(HITS) == 1 and took < 2.5, (err, len(HITS), took)
    # D4: an attempt that outlives the hard deadline (server keeps the call open
    # past the per-phase httpx timeout) is abandoned but billed; its cost is collected
    LC.drain_abandoned()
    real_send = c._send
    c._send = lambda m, t: (time.sleep(t + 0.5), real_send(m, 30))[1]
    (res, err) = case([(200, 0)], 1.0)
    assert isinstance(err, LC.LLMTimeout), err
    fin, still = LC.drain_abandoned()
    assert still == 1 and not fin, (fin, still)
    time.sleep(1.5)
    fin, still = LC.drain_abandoned()
    assert still == 0 and len(fin) == 1 and fin[0]['cost'] == 1e-6 and fin[0]['model'] == 'm', fin
    c._send = real_send

    # D4: HTTP 200 bodies carrying a provider error are transient, retried, not parse failures
    (res, err) = case([('err200', 0), (200, 0)], 10)
    assert err is None and res[1]['attempts'] == 2 and len(HITS) == 2, (err, HITS)
    (res, err) = case([('fin_err', 0), (200, 0)], 10)
    assert err is None and res[1]['attempts'] == 2 and len(HITS) == 2, (err, HITS)
    (res, err) = case([('fin_err', 0)] * 3, 20)
    assert isinstance(err, LC.LLMTransportError) and len(HITS) == 3, (err, len(HITS))

    (res, err) = case([(500, 0)] * 5, 20)
    assert isinstance(err, LC.LLMTransportError) and len(HITS) == 3, (err, len(HITS))
    srv.shutdown()
    print('PASS sdk transport: max_retries=0, one request per attempt, 429 retried, '
          '402 -> auth error, slow reply -> timeout after 1 request, abandoned attempt cost '
          'collected, 200-with-error bodies retried as transport errors, 500 x3 -> transport '
          'error, request body and provenance fields correct')


if __name__ == '__main__':
    main()

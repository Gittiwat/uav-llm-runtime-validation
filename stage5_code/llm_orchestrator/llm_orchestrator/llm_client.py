"""Minimal OpenRouter (OpenAI-compatible) chat client that returns JSON.

Transport is auto-selected:
  * if the ``openai`` SDK is importable, it is used;
  * otherwise we fall back to a plain ``requests`` POST to the REST endpoint.

Either way the public API is the same and the call enforces a JSON object
response. The API key is read from the environment by the caller and passed in —
it is NEVER hard-coded here.

Stage 5 (Amendment A1) behaviour:
  * ``timeout`` is a WALL-CLOCK deadline for the whole call. The OpenAI SDK is
    built with ``max_retries=0`` (its default of 2 silently retried timeouts and
    errors, so one call could take about three times the timeout). Transient
    errors (connection, HTTP 408/409/429/5xx) are retried here at most
    ``transient_retries`` times, only while time remains before the deadline.
    A reply that arrives after the deadline raises ``LLMTimeout`` ('late').
  * HTTP 401/402/403 raise ``LLMAuthError`` (bad key / no credit / blocked):
    the campaign must stop instead of silently running Hungarian.
  * ``temperature`` (default 0.0; ``None`` = provider default, used only by the
    replay reasoning arm), ``provider``, ``reasoning`` and ``max_tokens``.
  * ``info`` carries served model, served provider, generation id, finish
    reason, reasoning tokens and the number of HTTP attempts.
  * A reply whose content is not a JSON object raises ``LLMParseError`` with
    ``info`` (usage + raw text) attached.
  * D4: an HTTP 200 body without choices or with finish_reason 'error' (a
    provider failure relayed by OpenRouter) is a transient transport error,
    retried inside the deadline, not a model parse failure. Attempts abandoned
    at the hard deadline are tracked so their cost can be added later
    (``drain_abandoned``).
"""

import json
import re
import threading
import time

try:
    from openai import OpenAI  # type: ignore
    import openai as _openai  # type: ignore
    _HAVE_OPENAI = True
except Exception:  # noqa: BLE001 - SDK optional
    _HAVE_OPENAI = False

try:
    import requests  # type: ignore
    _HAVE_REQUESTS = True
except Exception:  # noqa: BLE001
    _HAVE_REQUESTS = False

TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
AUTH_STATUS = {401, 402, 403}

# Attempts abandoned at the hard deadline keep running in a daemon thread and
# are still billed. They are kept here so a caller with a cost cap (the replay)
# can add their cost once they finish (drain_abandoned).
_ABANDONED = []
_ABANDONED_LOCK = threading.Lock()


def drain_abandoned():
    """Usage dicts (with 'model') of abandoned attempts that have finished
    since the last call, plus the number still running."""
    done = []
    with _ABANDONED_LOCK:
        keep = []
        for th, box, model in _ABANDONED:
            if th.is_alive():
                keep.append((th, box, model))
                continue
            res = box.get('res')
            if res is not None:
                u = LLMClient._usage(LLMClient._get(res[0], 'usage'))
                u.update(model=model, generation_id=LLMClient._get(res[0], 'id'))
                done.append(u)
        _ABANDONED[:] = keep
        return done, len(keep)


class LLMParseError(ValueError):
    """The API call completed but the content is not a parseable JSON object."""

    def __init__(self, msg: str, info: dict):
        super().__init__(msg)
        self.info = info


class LLMTimeout(Exception):
    """No usable reply before the wall-clock deadline. ``info`` holds usage
    when a reply did arrive, but late (it is billed, so it is still recorded)."""

    def __init__(self, msg: str, info: dict = None):
        super().__init__(msg)
        self.info = info or {}


class LLMAuthError(Exception):
    """HTTP 401/402/403: key invalid, credit exhausted or access blocked."""


class LLMTransportError(Exception):
    """Any other transport failure after the allowed transient retries."""


class LLMClient:
    """Thin wrapper around an OpenAI-compatible chat-completions endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature=0.0, provider: dict = None,
                 reasoning: dict = None, max_tokens: int = None,
                 transient_retries: int = 2):
        if not api_key:
            raise ValueError("LLMClient requires a non-empty api_key")
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model
        self.temperature = None if temperature is None else float(temperature)
        self.provider = dict(provider) if provider else None
        self.reasoning = dict(reasoning) if reasoning else None
        self.max_tokens = int(max_tokens) if max_tokens else None
        self.transient_retries = int(transient_retries)
        self._client = None
        if _HAVE_OPENAI:
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key,
                                  max_retries=0)

    @property
    def transport(self) -> str:
        return 'openai-sdk' if self._client is not None else 'requests'

    @staticmethod
    def _parse_content(content: str) -> dict:
        """Parse the model reply into a dict, tolerating markdown fences.

        Some models (e.g. deepseek) wrap JSON in ```json ... ``` even when a
        JSON response_format is requested, so plain json.loads fails. Strip a
        fenced block if present, else fall back to the outermost {...} span.
        """
        if content is None:
            raise ValueError("empty model content")
        text = content.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        try:
            out = json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find('{'), text.rfind('}')
            if start != -1 and end > start:
                out = json.loads(text[start:end + 1])
            else:
                raise
        if not isinstance(out, dict):
            raise ValueError(f"top-level JSON is {type(out).__name__}, not object")
        return out

    # ------------------------------------------------------------------ #
    def complete_json(self, system: str, user: str, timeout: float):
        """Return ``(parsed_dict, info)`` for a system + user prompt."""
        return self.complete_messages(
            [{'role': 'system', 'content': system},
             {'role': 'user', 'content': user}], timeout)

    def complete_messages(self, messages, timeout: float):
        """Return ``(parsed_dict, info)`` for a full message list.

        Raises ``LLMTimeout``, ``LLMAuthError``, ``LLMTransportError`` or
        ``LLMParseError`` (the last carries ``.info``).
        """
        t0 = time.monotonic()
        deadline = t0 + float(timeout)
        attempts = 0
        backoff = 1.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.2:
                raise LLMTimeout(f'deadline {timeout}s reached after {attempts} attempt(s)')
            attempts += 1
            try:
                resp, choice0, content = self._send_with_deadline(messages, remaining)
                break
            except LLMAuthError:
                raise
            except _Transient as exc:
                if exc.is_timeout:
                    raise LLMTimeout(f'timed out ({exc}) after {attempts} attempt(s)') from exc
                left = deadline - time.monotonic()
                if attempts > self.transient_retries or left <= backoff + 0.5:
                    raise LLMTransportError(f'{exc} after {attempts} attempt(s)') from exc
                time.sleep(backoff)
                backoff *= 2
        elapsed = time.monotonic() - t0
        info = self._usage(self._get(resp, 'usage'))
        info.update({
            'raw': content,
            'served_model': self._get(resp, 'model'),
            'served_provider': self._get(resp, 'provider'),
            'generation_id': self._get(resp, 'id'),
            'finish_reason': self._get(choice0, 'finish_reason'),
            'attempts': attempts,
        })
        if elapsed > float(timeout):
            # Wall-clock rule: a reply after the deadline is not usable.
            raise LLMTimeout(f'late reply ({elapsed:.1f}s > {timeout}s)', info)
        try:
            return self._parse_content(content), info
        except (ValueError, TypeError) as exc:
            raise LLMParseError(f'unparseable json: {exc}', info) from exc

    # ------------------------------------------------------------------ #
    def _body_fields(self) -> dict:
        body = {'response_format': {'type': 'json_object'}}
        if self.temperature is not None:
            body['temperature'] = self.temperature
        if self.max_tokens:
            body['max_tokens'] = self.max_tokens
        return body

    def _extra_fields(self) -> dict:
        """OpenRouter-specific request fields (usage, provider, reasoning)."""
        extra = {'usage': {'include': True}}
        if self.provider:
            extra['provider'] = self.provider
        if self.reasoning:
            extra['reasoning'] = self.reasoning
        return extra

    def _send_with_deadline(self, messages, remaining):
        """Run one HTTP attempt in a helper thread and stop waiting at the
        deadline. httpx timeouts are per phase (connect/read/...), so a server
        that keeps sending bytes could otherwise hold the call past the
        deadline. An abandoned attempt finishes in the background and its
        result is discarded."""
        box = {}

        def work():
            try:
                box['res'] = self._send(messages, remaining)
            except BaseException as exc:  # noqa: BLE001
                box['err'] = exc
        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(remaining + 0.05)
        if th.is_alive():
            with _ABANDONED_LOCK:
                _ABANDONED.append((th, box, self.model))
            raise _Transient(f'hard deadline {remaining:.1f}s', is_timeout=True)
        if 'err' in box:
            raise box['err']
        return box['res']

    def _send(self, messages, timeout):
        """One HTTP attempt. Returns (resp, choice0, content)."""
        if self._client is not None:
            try:
                resp = self._client.chat.completions.create(
                    model=self.model, messages=messages, timeout=timeout,
                    extra_body=self._extra_fields(), **self._body_fields())
            except _openai.APITimeoutError as exc:
                raise _Transient(str(exc), is_timeout=True) from exc
            except _openai.APIConnectionError as exc:
                raise _Transient(f'connection: {exc}') from exc
            except _openai.APIStatusError as exc:
                code = getattr(exc, 'status_code', None)
                if code in AUTH_STATUS:
                    raise LLMAuthError(f'HTTP {code}: {exc}') from exc
                if code in TRANSIENT_STATUS:
                    raise _Transient(f'HTTP {code}: {exc}') from exc
                raise LLMTransportError(f'HTTP {code}: {exc}') from exc
            choices = getattr(resp, 'choices', None)
            if not choices or self._get(choices[0], 'finish_reason') == 'error':
                raise _Transient(f'provider error in HTTP 200 body: {self._get(resp, "error")}')
            choice0 = choices[0]
            return resp, choice0, choice0.message.content
        if not _HAVE_REQUESTS:
            raise RuntimeError("neither 'openai' nor 'requests' is available")
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            'HTTP-Referer': 'https://github.com/llm_orchestrator',
            'X-Title': 'llm_orchestrator',
        }
        body = {'model': self.model, 'messages': messages}
        body.update(self._body_fields())
        body.update(self._extra_fields())
        try:
            r = requests.post(f'{self.base_url}/chat/completions',
                              headers=headers, json=body, timeout=timeout)
        except requests.Timeout as exc:
            raise _Transient(str(exc), is_timeout=True) from exc
        except requests.ConnectionError as exc:
            raise _Transient(f'connection: {exc}') from exc
        code = getattr(r, 'status_code', 200)
        if code in AUTH_STATUS:
            raise LLMAuthError(f'HTTP {code}')
        if code in TRANSIENT_STATUS:
            raise _Transient(f'HTTP {code}')
        r.raise_for_status()
        data = r.json()
        choices = data.get('choices')
        if not choices or choices[0].get('finish_reason') == 'error':
            raise _Transient(f"provider error in HTTP 200 body: {data.get('error')}")
        choice0 = choices[0]
        return data, choice0, choice0['message']['content']

    @staticmethod
    def _get(obj, key):
        """Read a field from an SDK object or a dict (also pydantic extras)."""
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        val = getattr(obj, key, None)
        if val is None:
            extra = getattr(obj, 'model_extra', None) or {}
            val = extra.get(key)
        return val

    @classmethod
    def _usage(cls, usage) -> dict:
        """Token/cost usage from an SDK usage object or a plain dict."""
        details = cls._get(usage, 'completion_tokens_details')
        return {
            'prompt_tokens': cls._get(usage, 'prompt_tokens'),
            'completion_tokens': cls._get(usage, 'completion_tokens'),
            'total_tokens': cls._get(usage, 'total_tokens'),
            'cost': cls._get(usage, 'cost'),
            'reasoning_tokens': cls._get(details, 'reasoning_tokens'),
        }


class _Transient(Exception):
    def __init__(self, msg, is_timeout=False):
        super().__init__(msg)
        self.is_timeout = is_timeout

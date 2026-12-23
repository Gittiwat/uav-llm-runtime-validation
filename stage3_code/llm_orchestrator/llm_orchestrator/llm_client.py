"""Minimal OpenRouter (OpenAI-compatible) chat client that returns JSON.

Transport is auto-selected:
  * if the ``openai`` SDK is importable, it is used;
  * otherwise we fall back to a plain ``requests`` POST to the REST endpoint.

Either way the public API is the same and the call enforces a JSON object
response. The API key is read from the environment by the caller and passed in —
it is NEVER hard-coded here.
"""

import json
import re

try:
    from openai import OpenAI  # type: ignore
    _HAVE_OPENAI = True
except Exception:  # noqa: BLE001 - SDK optional
    _HAVE_OPENAI = False

try:
    import requests  # type: ignore
    _HAVE_REQUESTS = True
except Exception:  # noqa: BLE001
    _HAVE_REQUESTS = False


class LLMClient:
    """Thin wrapper around an OpenAI-compatible chat-completions endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str):
        if not api_key:
            raise ValueError("LLMClient requires a non-empty api_key")
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model
        self._client = None
        if _HAVE_OPENAI:
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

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
            return json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find('{'), text.rfind('}')
            if start != -1 and end > start:
                return json.loads(text[start:end + 1])
            raise

    def complete_json(self, system: str, user: str, timeout: float):
        """Return ``(parsed_dict, info)`` from the model's reply.

        ``info`` = ``{'raw', 'prompt_tokens', 'completion_tokens',
        'total_tokens', 'cost'}`` for Stage 3 logging (raw response persisted,
        tokens/cost summed per run). Missing usage fields are ``None``.

        Raises on transport error, timeout, or unparseable content — the caller
        is expected to catch and fall back.
        """
        if self._client is not None:
            return self._via_openai(system, user, timeout)
        if _HAVE_REQUESTS:
            return self._via_requests(system, user, timeout)
        raise RuntimeError("neither 'openai' nor 'requests' is available")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _usage_from_obj(usage) -> dict:
        """Extract token/cost usage from an OpenAI-SDK usage object."""
        if usage is None:
            return {'prompt_tokens': None, 'completion_tokens': None,
                    'total_tokens': None, 'cost': None}
        extra = getattr(usage, 'model_extra', None) or {}
        return {
            'prompt_tokens': getattr(usage, 'prompt_tokens', None),
            'completion_tokens': getattr(usage, 'completion_tokens', None),
            'total_tokens': getattr(usage, 'total_tokens', None),
            'cost': getattr(usage, 'cost', None) or extra.get('cost'),
        }

    @staticmethod
    def _usage_from_dict(usage: dict) -> dict:
        usage = usage or {}
        return {
            'prompt_tokens': usage.get('prompt_tokens'),
            'completion_tokens': usage.get('completion_tokens'),
            'total_tokens': usage.get('total_tokens'),
            'cost': usage.get('cost'),
        }

    def _via_openai(self, system: str, user: str, timeout: float):
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
            response_format={'type': 'json_object'},
            temperature=0.0,
            timeout=timeout,
            # Ask OpenRouter to include cost in usage (harmless elsewhere).
            extra_body={'usage': {'include': True}},
        )
        content = resp.choices[0].message.content
        info = self._usage_from_obj(getattr(resp, 'usage', None))
        info['raw'] = content
        return self._parse_content(content), info

    def _via_requests(self, system: str, user: str, timeout: float):
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            # Optional OpenRouter attribution headers (harmless if ignored).
            'HTTP-Referer': 'https://github.com/llm_orchestrator',
            'X-Title': 'llm_orchestrator',
        }
        body = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
            'response_format': {'type': 'json_object'},
            'temperature': 0.0,
            'usage': {'include': True},
        }
        r = requests.post(
            f'{self.base_url}/chat/completions',
            headers=headers, json=body, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        content = data['choices'][0]['message']['content']
        info = self._usage_from_dict(data.get('usage'))
        info['raw'] = content
        return self._parse_content(content), info

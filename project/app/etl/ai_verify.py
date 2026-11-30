"""Optional semantic verifier for :mod:`app.etl.normalize` (pipeline step 6).

The normalizer only *auto-merges* values it is deterministically sure about
(HIGH band).  Borderline groups (MEDIUM band) are handed to a ``verifier``
callable, if one is configured, which returns::

    {"same_entity": bool, "canonical_value": str | None,
     "confidence": float, "reason": str}

This module provides:

* :func:`noop_verifier` - always "not sure"; MEDIUM groups then go to review.
* :class:`OllamaVerifier` - asks a LOCAL Ollama model.  Raises
  :class:`VerifierUnavailable` when it cannot run, so the normalizer cleanly
  falls back to human review.
* :class:`OllamaClient` - the one place this app talks to a model.  Standard
  library only; refuses remote hosts and cloud-hosted models, so no data can
  leave this machine.

The normalizer caches every verdict (see ``MappingCache``), so each distinct
group is sent to the model at most once.
"""

from __future__ import annotations

import ipaddress
import json
import os
import time
import urllib.request
from urllib.parse import urlsplit

from app.config import AI_CONCURRENCY, AI_RETRY_SECONDS, AI_WAIT_SECONDS
from app.locks import slot


class VerifierUnavailable(RuntimeError):
    """The verifier could not run (missing package / key / network)."""


def noop_verifier(column_name, column_type, values, context):
    return {
        "same_entity": False,
        "canonical_value": None,
        "confidence": 0.0,
        "reason": "no semantic verifier configured",
    }


_SYSTEM = (
    "You are a meticulous data-cleaning assistant deciding whether several "
    "spellings in one table column refer to the SAME real-world entity. "
    "Be conservative: only say they are the same when you are confident. "
    "A more specific place or a person's name is NOT the same as the shorter "
    "name (e.g. 'Lebanon' vs 'Lebanon River' vs 'Jordan Smith'). "
    "Reply with ONLY a JSON object, no prose."
)

_INSTRUCTIONS = (
    'Return exactly: {{"same_entity": <true|false>, "canonical_value": '
    '<string or null>, "confidence": <0..1>, "reason": <short string>}}. '
    'If same_entity is true, canonical_value must be the best human-readable '
    'form (prefer an official, non-abbreviated {ctype} name in the column\'s '
    'main language).'
)


_LOCAL_NAMES = {"localhost", "ollama", "host.docker.internal"}
DEFAULT_MODEL = "gemma3:latest"


def _local_url(url):
    """``url`` if it is on this machine / Docker host, else ValueError."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host in _LOCAL_NAMES
    if parts.scheme != "http" or not local:
        raise ValueError(f"OLLAMA_URL must be a local address (got {url!r})")
    return url.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# no proxies and no redirects: a request goes to the local server or nowhere
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


_down_until = 0.0


def _ai_folder():
    from app.etl import rule_store

    return rule_store.db_path().parent        # the folder every process shares


class _ChatModel:
    """What every provider offers: ``chat_json`` (one schema-constrained reply)
    and, built on it, ``map_values``."""

    model = ""
    last_seconds = 0.0

    def chat_json(self, system, user, schema, *, seed=1):  # pragma: no cover - abstract
        raise NotImplementedError

    def map_values(self, system, prompt, values, allowed=None, *, seed=1):
        """{value: result} for exactly the given values.  Answers are keyed by
        position and all required, so the model can neither skip a value nor
        invent one; results are limited to ``allowed`` when given."""
        result = {"type": "string"}
        if allowed:
            result["enum"] = list(allowed)
        keys = {f"v{i}": v for i, v in enumerate(values, 1)}
        schema = {"type": "object", "required": list(keys),
                  "properties": {k: result for k in keys}}
        user = prompt + (f"\nAllowed answers: {json.dumps(allowed, ensure_ascii=False)}"
                         if allowed else "")
        user += ("\nAnswer each value under its own key.\nvalues: "
                 + json.dumps(keys, ensure_ascii=False))
        data = self.chat_json(system, user, schema, seed=seed)
        out = {}
        for key, value in keys.items():
            answer = data.get(key)
            if not isinstance(answer, str):
                raise ValueError("model skipped a value")
            out[value] = answer if not allowed or answer in allowed else "unknown"
        return out


def _guarded_call(request, timeout):
    """One model request under the shared concurrency slot and outage pause."""
    global _down_until
    if time.monotonic() < _down_until:
        raise VerifierUnavailable("the AI was unavailable a moment ago")
    with slot(_ai_folder(), "ai", AI_CONCURRENCY, AI_WAIT_SECONDS) as free:
        if not free:
            raise VerifierUnavailable("the AI is busy")
        started = time.perf_counter()
        try:
            with _opener.open(request, timeout=timeout) as resp:
                reply = json.load(resp)
        except Exception as exc:              # down / model missing / timeout
            _down_until = time.monotonic() + AI_RETRY_SECONDS
            raise VerifierUnavailable(f"AI call failed ({exc})") from exc
    return reply, round(time.perf_counter() - started, 2)


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterClient(_ChatModel):
    """A hosted model through OpenRouter.  Data LEAVES this machine, so it only
    works when the administrator set all of: ``AI_PROVIDER=openrouter``,
    ``AI_ALLOW_CLOUD=yes``, ``OPENROUTER_API_KEY`` and ``OPENROUTER_MODEL``.
    What is sent is what the local model gets: anonymised numbers, category
    words, never personal or identifier columns."""

    def __init__(self, model=None, timeout=None):
        if os.environ.get("AI_ALLOW_CLOUD", "").lower() != "yes":
            raise ValueError("a hosted AI needs AI_ALLOW_CLOUD=yes (data leaves this machine)")
        self.key = os.environ.get("OPENROUTER_API_KEY") or ""
        self.model = model or os.environ.get("OPENROUTER_MODEL") or ""
        if not self.key or not self.model:
            raise ValueError("OPENROUTER_API_KEY and OPENROUTER_MODEL must be set")
        self.timeout = float(timeout or os.environ.get("AI_TIMEOUT") or 120)
        self.last_seconds = 0.0

    def chat_json(self, system, user, schema, *, seed=1):
        body = json.dumps({
            "model": self.model, "temperature": 0, "seed": seed,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": schema}},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }).encode("utf-8")
        request = urllib.request.Request(OPENROUTER_URL, body, {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
            "X-Title": "data-cleaner"})
        reply, self.last_seconds = _guarded_call(request, self.timeout)
        return json.loads(reply["choices"][0]["message"]["content"])


class OllamaClient(_ChatModel):
    def __init__(self, model=None, timeout=None):
        self.model = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL
        if "cloud" in self.model.lower():
            raise ValueError("cloud-hosted models are not allowed (local only)")
        self.url = _local_url(os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434")
        self.timeout = float(timeout or os.environ.get("OLLAMA_TIMEOUT") or 120)
        self.last_seconds = 0.0

    def chat_json(self, system, user, schema, *, seed=1):
        """One schema-constrained reply as a Python object.

        At most ``AI_CONCURRENCY`` calls run at a time, over all processes; after
        an outage the model is left alone for ``AI_RETRY_SECONDS``, so a broken
        model costs one timeout and not one per file.
        """
        body = json.dumps({
            "model": self.model, "stream": False, "format": schema,
            "keep_alive": "5m",
            "options": {"temperature": 0, "seed": seed, "num_ctx": 4096,
                        "num_predict": 2048},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }).encode("utf-8")
        request = urllib.request.Request(
            self.url + "/api/chat", body, {"Content-Type": "application/json"})
        reply, self.last_seconds = _guarded_call(request, self.timeout)
        # malformed output is the model's fault, not an outage -> ValueError
        return json.loads(reply["message"]["content"])


class OllamaVerifier:
    """Semantic verifier backed by a local Ollama model."""

    def __init__(self, model=None):
        self.client = OllamaClient(model)

    def __call__(self, column_name, column_type, values, context):
        user = (
            f"Column name: {column_name!r}\nLikely column type: {column_type}\n"
            f"Values to compare: {json.dumps(list(values), ensure_ascii=False)}\n\n"
            + _INSTRUCTIONS.format(ctype=column_type)
        )
        schema = {
            "type": "object",
            "required": ["same_entity", "canonical_value", "confidence", "reason"],
            "properties": {
                "same_entity": {"type": "boolean"},
                "canonical_value": {"type": ["string", "null"]},
                "confidence": {"type": "number"}, "reason": {"type": "string"}},
        }
        data = self.client.chat_json(_SYSTEM, user, schema)
        return _parse_verdict(json.dumps(data))


def _parse_verdict(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise VerifierUnavailable(f"model did not return JSON: {text[:200]!r}")
    try:
        data = json.loads(text[start:end + 1])
    except ValueError as exc:
        raise VerifierUnavailable(f"model JSON was invalid ({exc})")
    same = bool(data.get("same_entity"))
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    canon = data.get("canonical_value")
    return {
        "same_entity": same,
        "canonical_value": canon if isinstance(canon, str) and canon else None,
        "confidence": max(0.0, min(conf, 1.0)),
        "reason": str(data.get("reason") or "")[:500],
    }


def build_verifier(spec):
    """Turn a config value into a verifier callable.

    ``None`` / ``False`` -> None (MEDIUM groups go to review).
    ``"ollama"`` / ``"ai"`` -> :class:`OllamaVerifier` (local only).
    ``{"model": name}`` -> ``OllamaVerifier(model=name)``.
    a callable is returned as-is.
    """
    if not spec:
        return None
    if callable(spec):
        return spec
    if isinstance(spec, str):
        if spec.lower() in ("ollama", "ai", "local"):
            return OllamaVerifier()
        raise ValueError(f"unknown verifier {spec!r}")
    if isinstance(spec, dict) and set(spec) <= {"model"}:
        return OllamaVerifier(**spec)
    raise ValueError(f"unusable verifier spec: {spec!r}")

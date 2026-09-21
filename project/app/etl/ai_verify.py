"""Optional semantic verifier for :mod:`app.etl.normalize` (pipeline step 6).

The normalizer only *auto-merges* values it is deterministically sure about
(HIGH band).  Borderline groups (MEDIUM band) are handed to a ``verifier``
callable, if one is configured, which returns::

    {"same_entity": bool, "canonical_value": str | None,
     "confidence": float, "reason": str}

This module provides:

* :func:`noop_verifier` - always "not sure"; MEDIUM groups then go to review.
* :class:`ClaudeVerifier` - asks Claude (Anthropic API).  Requires the
  ``anthropic`` package and an ``ANTHROPIC_API_KEY``; raises
  :class:`VerifierUnavailable` from ``__call__`` otherwise so the normalizer
  cleanly falls back to human review.

The normalizer caches every verdict (see ``MappingCache``), so each distinct
group is sent to the model at most once.
"""

from __future__ import annotations

import json
import os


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


class ClaudeVerifier:
    """Semantic verifier backed by the Anthropic Messages API."""

    def __init__(self, model="claude-sonnet-5", *, api_key=None, max_tokens=400,
                 timeout=30):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._client = None

    def _client_or_raise(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise VerifierUnavailable("ANTHROPIC_API_KEY is not set")
        try:
            import anthropic
        except ImportError as exc:
            raise VerifierUnavailable(f"the 'anthropic' package is missing ({exc})")
        self._client = anthropic.Anthropic(api_key=self.api_key,
                                           timeout=self.timeout)
        return self._client

    def __call__(self, column_name, column_type, values, context):
        client = self._client_or_raise()
        counts = (context or {}).get("counts") or {}
        listing = "\n".join(
            f"  - {v!r}"
            + (f"  (appears {counts[v]}x)" if counts.get(v) else "")
            + (f"  [reference match: {context['reference_hits'][v]}]"
               if (context or {}).get("reference_hits", {}).get(v) else "")
            for v in values
        )
        user = (
            f"Column name: {column_name!r}\n"
            f"Likely column type: {column_type}\n"
            f"Values to compare:\n{listing}\n\n"
            + _INSTRUCTIONS.format(ctype=column_type)
        )
        try:
            resp = client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=_SYSTEM,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(
                block.text for block in resp.content
                if getattr(block, "type", None) == "text"
            ).strip()
        except Exception as exc:                       # network / auth / quota
            raise VerifierUnavailable(f"Anthropic API call failed ({exc})")

        return _parse_verdict(text)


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
    ``"claude"`` / ``"anthropic"`` -> :class:`ClaudeVerifier` (lazy - only
    fails when actually called without a key / package).
    ``dict`` -> ``ClaudeVerifier(**dict)``.
    a callable is returned as-is.
    """
    if not spec:
        return None
    if callable(spec):
        return spec
    if isinstance(spec, str):
        if spec.lower() in ("claude", "anthropic", "ai"):
            return ClaudeVerifier()
        raise ValueError(f"unknown verifier {spec!r}")
    if isinstance(spec, dict):
        return ClaudeVerifier(**spec)
    raise ValueError(f"unusable verifier spec: {spec!r}")

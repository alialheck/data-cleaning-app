"""Read age-range definitions from a plain-text reference file.

The ranges are NOT hard-coded - they come from whatever ``.txt`` file sits in
the ``dataset/`` folder (upload a new one via ``POST /groups/reference``).  One
range per line; a header line and blank lines are ignored; a trailing ``/`` is
tolerated.  Supported forms::

    0<5        ->  0 <= age < 5
    <5         ->  0 <= age < 5
    5-9        ->  5 <= age <= 9
    18-19      ->  18 <= age <= 19
    64+        ->  age >= 64
    42         ->  age == 42

``parse_age_range`` returns ``{"label", "lo", "hi", "hi_inclusive"}`` (``hi`` is
``None`` for an open-ended ``N+``).  ``load_ranges`` returns the list for a file
or the newest ``.txt`` in a directory.
"""

from __future__ import annotations

import re
from pathlib import Path

_DASH = str.maketrans({"–": "-", "—": "-", "−": "-"})


def parse_age_range(text):
    raw = str(text).strip().rstrip("/").strip()
    if not raw:
        return None
    t = raw.translate(_DASH).replace(" ", "")

    m = re.fullmatch(r"(\d+)\+", t)                       # 64+
    if m:
        return {"label": raw, "lo": int(m.group(1)), "hi": None,
                "hi_inclusive": True}

    m = re.fullmatch(r"(\d+)?<(\d+)", t)                  # 0<5  /  <5
    if m:
        return {"label": raw, "lo": int(m.group(1) or 0), "hi": int(m.group(2)),
                "hi_inclusive": False}

    m = re.fullmatch(r"(\d+)-(\d+)", t)                   # 5-9
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return {"label": raw, "lo": min(a, b), "hi": max(a, b),
                "hi_inclusive": True}

    m = re.fullmatch(r"(\d+)", t)                         # 42
    if m:
        n = int(m.group(1))
        return {"label": raw, "lo": n, "hi": n, "hi_inclusive": True}

    return None


def _ranges_from_text(text):
    out, seen = [], set()
    for line in text.splitlines():
        line = line.split("#", 1)[0]
        parsed = parse_age_range(line)
        if parsed and parsed["label"] not in seen:
            seen.add(parsed["label"])
            out.append(parsed)
    return out


def reference_file(path):
    """Resolve ``path`` to a concrete ``.txt`` file.

    A file path is returned as-is (if it exists); a directory yields its
    most-recently-modified ``.txt``; anything else -> ``None``.
    """
    p = Path(path)
    if p.is_file():
        return p
    if p.is_dir():
        txts = sorted(p.glob("*.txt"), key=lambda f: f.stat().st_mtime, reverse=True)
        return txts[0] if txts else None
    return None


def load_ranges(path):
    f = reference_file(path)
    if f is None:
        return []
    try:
        return _ranges_from_text(f.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


def find_range(path, label):
    """The range whose label matches ``label`` (case / space-insensitive)."""
    key = str(label).strip().lower().replace(" ", "")
    for r in load_ranges(path):
        if r["label"].strip().lower().replace(" ", "") == key:
            return r
    return None

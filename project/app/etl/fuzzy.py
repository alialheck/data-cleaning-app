"""Dependency-free fuzzy value matching for text / categorical columns.

Detects that different spellings mean the same thing - ``"mohammad"`` /
``"mhmd"`` / ``"Mohamed"`` - and groups them.  Used by ``clean.py`` phase 3.7
when the caller sets ``fuzzy_dedupe`` to:

* ``"flag"``      - cluster the near-identical spellings and add
                    ``flag_fuzzy_<col>`` to every row holding a non-canonical one;
* ``"canonical"`` - also rewrite every variant to the cluster's most common
                    spelling (each rewrite is logged cell-by-cell).

The method is blocking + union-find, no external libraries:

1. Every distinct value gets two keys - a digraph-normalised **consonant
   skeleton** (``phonetic_key``: ``"mohammad"`` and ``"mhmd"`` both -> ``"mhmd"``)
   and a classic **Soundex** code.
2. Values are compared only inside a shared block (same skeleton, or same
   Soundex).  Two values are linked when the skeletons are equal, or
   Jaro-Winkler similarity clears the threshold, or the skeletons are within
   one edit.
3. Each connected component with >= 2 spellings is a cluster; its canonical
   form is the most frequent spelling (ties -> longest, then alphabetical).

Fuzzy matching always risks over-merging ("mohammad" vs "mahmoud" share a
skeleton), which is why the feature is opt-in and defaults to *flag*, not
rewrite.
"""

import re
import unicodedata

_VOWELS = frozenset("aeiou")
_SKELETON_DROP = frozenset("aeiouy")   # 'y' acts as a vowel inside a skeleton

# multi-letter spellings that map to one sound; applied before vowels drop
_DIGRAPHS = (
    ("sch", "sk"), ("tsch", "ch"),
    ("ph", "f"), ("gh", "g"), ("ck", "k"), ("kh", "k"), ("ch", "k"),
    ("sh", "s"), ("th", "t"), ("wr", "r"), ("qu", "k"), ("wh", "w"),
    ("dg", "j"), ("mb", "m"), ("mn", "m"), ("ps", "s"), ("kn", "n"),
    ("gn", "n"), ("ce", "se"), ("ci", "si"),
)

_SOUNDEX_MAP = {}
for _chars, _d in (("bfpv", "1"), ("cgjkqsxz", "2"), ("dt", "3"),
                   ("l", "4"), ("mn", "5"), ("r", "6")):
    for _c in _chars:
        _SOUNDEX_MAP[_c] = _d


def _ascii_lower(value):
    """Lower-case, strip accents, keep a-z only."""
    s = unicodedata.normalize("NFKD", str(value))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.lower())


def phonetic_key(value):
    """Digraph-normalised consonant skeleton.

    ``"mohammad" -> "mhmd"``, ``"mhmd" -> "mhmd"``, ``"stephen" -> "stfn"``,
    ``"steven" -> "stvn"``.
    """
    s = _ascii_lower(value)
    if not s:
        return ""
    for a, b in _DIGRAPHS:
        s = s.replace(a, b)
    s = "".join(ch for ch in s if ch not in _SKELETON_DROP)
    out = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def soundex(value):
    """Classic Soundex code, e.g. ``"robert" -> "R163"``."""
    s = _ascii_lower(value).upper()
    if not s:
        return ""
    result = s[0]
    prev = _SOUNDEX_MAP.get(s[0].lower(), "0")
    for ch in s[1:]:
        if len(result) >= 4:
            break
        code = _SOUNDEX_MAP.get(ch.lower(), "0")
        if code != "0":
            if code != prev:
                result += code
            prev = code
        elif ch in "HW":
            pass                      # same code across H/W collapses
        else:
            prev = "0"                # a vowel resets, so a repeat is re-coded
    return (result + "000")[:4]


def jaro(a, b):
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    reach = max(max(la, lb) // 2 - 1, 0)
    a_match = [False] * la
    b_match = [False] * lb
    matches = 0
    for i in range(la):
        lo = max(0, i - reach)
        hi = min(i + reach + 1, lb)
        for j in range(lo, hi):
            if not b_match[j] and a[i] == b[j]:
                a_match[i] = b_match[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    transpositions = 0
    k = 0
    for i in range(la):
        if a_match[i]:
            while not b_match[k]:
                k += 1
            if a[i] != b[k]:
                transpositions += 1
            k += 1
    transpositions //= 2
    return (matches / la + matches / lb
            + (matches - transpositions) / matches) / 3


def jaro_winkler(a, b, prefix_weight=0.1, max_prefix=4):
    j = jaro(a, b)
    if j < 0.7:
        return j
    prefix = 0
    for x, y in zip(a[:max_prefix], b[:max_prefix]):
        if x != y:
            break
        prefix += 1
    return j + prefix * prefix_weight * (1 - j)


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class _UnionFind:
    def __init__(self, items):
        self._parent = {x: x for x in items}

    def find(self, x):
        parent = self._parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[ra] = rb


def _linked(a, b, key_a, key_b, threshold):
    if re.findall(r"\d+", str(a)) != re.findall(r"\d+", str(b)):
        return False                   # "Zone 1" and "Zone 2" are never one thing
    if key_a and key_a == key_b and min(len(key_a), len(key_b)) >= 2:
        return True
    la, lb = _ascii_lower(a), _ascii_lower(b)
    if jaro_winkler(la, lb) >= threshold:
        return True
    if (key_a and key_b and min(len(key_a), len(key_b)) >= 3
            and levenshtein(key_a, key_b) <= 1):
        return True
    return False


def cluster_values(counts, *, threshold=0.90, max_block=500):
    """Group near-identical spellings.

    ``counts``   - ``{value: row_count}`` for one column (nulls excluded).
    Returns ``[{"canonical", "members": [(value, count), ...], "rows"}]`` -
    one entry per cluster of >= 2 distinct spellings, largest first.
    """
    values = [v for v in counts if _ascii_lower(v)]
    if len(values) < 2:
        return []

    keys = {v: phonetic_key(v) for v in values}
    uf = _UnionFind(values)

    for keyfn in (phonetic_key, soundex):
        blocks = {}
        for v in values:
            k = keyfn(v)
            if k:
                blocks.setdefault(k, []).append(v)
        for block in blocks.values():
            if len(block) < 2 or len(block) > max_block:
                continue
            for i in range(len(block)):
                for j in range(i + 1, len(block)):
                    a, b = block[i], block[j]
                    if uf.find(a) != uf.find(b) and _linked(
                        a, b, keys[a], keys[b], threshold
                    ):
                        uf.union(a, b)

    groups = {}
    for v in values:
        groups.setdefault(uf.find(v), []).append(v)

    clusters = []
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda v: (-counts[v], -len(str(v)), str(v)))
        # similar to the canonical spelling itself, not merely to a neighbour
        members = [v for v in members if v == members[0]
                   or _linked(members[0], v, keys[members[0]], keys[v], threshold)]
        if len(members) < 2:
            continue
        clusters.append({
            "canonical": members[0],
            "members": [(v, counts[v]) for v in members],
            "rows": sum(counts[v] for v in members),
        })
    clusters.sort(key=lambda c: c["rows"], reverse=True)
    return clusters

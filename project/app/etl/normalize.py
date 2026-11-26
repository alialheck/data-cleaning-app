"""General-purpose, column-aware value normalization.

Detects values that stand for the same real-world entity across case, spacing,
punctuation, accents, transliteration, scripts (incl. Arabic <-> Latin),
abbreviations and typos - **without** merging look-alikes that are actually
different ("Lebanon" vs "Lebanon River").

Pipeline, in order (see ``tests/test_normalize.py`` and the README):

    1  basic normalize    -> one comparable key per distinct value
    2  exact grouping      -> values that collapse to the same key  (always HIGH)
    3  fuzzy candidates    -> token_sort / token_set / partial / Jaro-Winkler
    4  transliteration     -> latinise + compare (Arabic -> Latin, accents, ...)
    5  abbreviation        -> acronym / prefix / alias map / ISO codes
    6  semantic verify     -> an OPTIONAL ``verifier`` callable (e.g. Claude),
                              used only for the MEDIUM band; with no verifier,
                              MEDIUM groups are left for human review

Only steps 2-5 are deterministic.  Nothing is auto-merged unless it lands in the
HIGH band or a verifier confirms a MEDIUM group.  Every change is written to an
audit log and the originals stay recoverable from the returned ``mapping``.

Optional, used only if importable: ``unidecode`` (transliteration), ``pycountry``
(country / currency / language reference).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict

from app.etl.fuzzy import _UnionFind, jaro_winkler, levenshtein, phonetic_key, soundex

# --------------------------------------------------------------------------- #
# optional accelerators
# --------------------------------------------------------------------------- #
try:                                   # transliteration (Arabic/CJK/... -> ASCII)
    from unidecode import unidecode as _unidecode
except Exception:                      # pragma: no cover
    _unidecode = None

try:
    import pycountry as _pycountry
except Exception:                      # pragma: no cover
    _pycountry = None


# --------------------------------------------------------------------------- #
# Step 1 - basic normalization
# --------------------------------------------------------------------------- #
_APOSTROPHES = "‘’‛ʼ`´"
_DASHES = "‐‑‒–—―−"
_QUOTES = "“”„«»"
_ARABIC_DIACRITICS = re.compile(
    "[ؐ-ًؚ-ٰٟۖ-ۜ۟-ۨ"
    "۪-ۭ࣓-ࣿﹰ-ﹿ]"
)
_TATWEEL = "ـ"
_ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("٠١٢"
    "٣٤٥٦٧٨٩")}
_ARABIC_INDIC.update({ord(c): str(i) for i, c in enumerate("۰۱۲"
    "۳۴۵۶۷۸۹")})
# emoji / pictographs / flags / variation selectors / zero-width joiners
_SYMBOLS = re.compile(
    "[\U0001f000-\U0001faff☀-➿←-⇿⬀-⯿"
    "︎️‍⃣]"
)
_MULTISPACE = re.compile(r"\s+")
# keep currency / percent symbols - they are meaningful values, not punctuation
_KEEP_SYMBOLS = "$€£¥₹%"
_INNER_PUNCT = re.compile(r"[^\w\s؀-ۿ" + re.escape(_KEEP_SYMBOLS) + r"]+", re.UNICODE)

# tokens that don't, on their own, make two values different entities
_STOPWORDS = frozenset((
    "the", "of", "and", "a", "an", "de", "del", "la", "le", "el", "al", "du",
    "des", "van", "von", "the", "st", "st.", "mt", "mt.",
))


def basic_normalize(value, *, strip_symbols=True, arabic=True):
    """Step 1: a lower-cased, accent-free, punctuation-light comparison key.

    ``"  LEBANON! "`` / ``"Lebanon"`` / ``"lebanon"`` all -> ``"lebanon"``.
    Arabic text keeps its letters but loses harakat / tatweel; Arabic-Indic
    digits fold to ASCII.
    """
    if value is None:
        return ""
    s = unicodedata.normalize("NFKC", str(value))
    if strip_symbols:
        s = _SYMBOLS.sub(" ", s)
    for ch in _APOSTROPHES:
        s = s.replace(ch, "'")
    for ch in _DASHES:
        s = s.replace(ch, "-")
    for ch in _QUOTES:
        s = s.replace(ch, '"')
    if arabic:
        s = s.replace(_TATWEEL, "")
        s = _ARABIC_DIACRITICS.sub("", s)
        s = s.translate(_ARABIC_INDIC)
    s = s.casefold()
    # strip accents from Latin/other, leave Arabic block alone
    s = "".join(
        c for c in unicodedata.normalize("NFKD", s)
        if not unicodedata.combining(c)
    )
    s = _INNER_PUNCT.sub(" ", s)
    s = _MULTISPACE.sub(" ", s).strip(" _")
    return s


def _tokens(norm_key):
    return [t for t in norm_key.split(" ") if t]


def latinize(value):
    """Best-effort transliteration to lower-case ASCII letters/spaces."""
    if _unidecode is not None:
        out = _unidecode(str(value))
    else:                              # pragma: no cover - fallback
        out = "".join(
            c for c in unicodedata.normalize("NFKD", str(value))
            if ord(c) < 128
        )
    return _MULTISPACE.sub(" ", re.sub(r"[^a-z ]+", " ", out.lower())).strip()


# --------------------------------------------------------------------------- #
# Step 3 - similarity scorers
# --------------------------------------------------------------------------- #
def _lcs_len(a, b):
    """Longest common subsequence, bit-parallel (Hyyro): exact, and an order of
    magnitude faster than the table for words."""
    if len(a) > len(b):
        a, b = b, a
    if not a:
        return 0
    where = {}
    for i, ch in enumerate(a):
        where[ch] = where.get(ch, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for ch in b:
        u = v & where.get(ch, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - v.bit_count()


def _ratio(a, b):
    """Indel similarity 0..100 (rapidfuzz ``ratio`` equivalent)."""
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    return 200.0 * _lcs_len(a, b) / (len(a) + len(b))


def _token_sort_ratio(a, b):
    return _ratio(" ".join(sorted(_tokens(a))), " ".join(sorted(_tokens(b))))


def _token_set_ratio(a, b):
    ta, tb = set(_tokens(a)), set(_tokens(b))
    if not ta or not tb:
        return 0.0
    inter = " ".join(sorted(ta & tb))
    rest_a = (inter + " " + " ".join(sorted(ta - tb))).strip()
    rest_b = (inter + " " + " ".join(sorted(tb - ta))).strip()
    return max(_ratio(inter, rest_a), _ratio(inter, rest_b), _ratio(rest_a, rest_b))


def _partial_ratio(a, b):
    if not a or not b:
        return 0.0
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    best = 0.0
    for i in range(0, len(long) - len(short) + 1) or [0]:
        best = max(best, _ratio(short, long[i:i + len(short)]))
        if best == 100.0:
            break
    return best


def _wratio(a, b):
    if not a or not b:
        return 0.0
    base = _ratio(a, b)
    tsr = _token_sort_ratio(a, b) * 0.95
    tser = _token_set_ratio(a, b) * 0.95
    length_ratio = min(len(a), len(b)) / max(len(a), len(b))
    # a substring match between very different-length strings ("leb" in
    # "lebanon river") is weak evidence - discount it steeply
    if length_ratio < 0.4:
        pw = 0.4
    elif length_ratio < 0.8:
        pw = 0.75
    else:
        pw = 0.6
    partial = _partial_ratio(a, b) * pw
    return max(base, tsr, tser, partial)


def _best_score(a, b):
    return max(_wratio(a, b), _token_set_ratio(a, b), _token_sort_ratio(a, b),
               100.0 * jaro_winkler(a, b))


_LETTER_BIT = {}                 # ("a", 2) -> a bit: the third "a" of a word


def _letters(text):
    """The multiset of characters as one integer, so that what two texts have in
    common is a single ``&``."""
    seen, bits = {}, 0
    for ch in text:
        n = seen.get(ch, 0)
        seen[ch] = n + 1
        bits |= 1 << _LETTER_BIT.setdefault((ch, n), len(_LETTER_BIT) % 4096)
    return bits


def _score_ceiling(a, bits_a, words_a, b, bits_b, words_b):
    """A value :func:`_best_score` cannot exceed - much cheaper to compute."""
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    if not words_a.isdisjoint(words_b):
        return 100.0                                  # token_set can be anything
    common = (bits_a & bits_b).bit_count()
    short, long = (la, lb) if la < lb else (lb, la)
    share = short / long
    partial = 100.0 * min(common / short, 1.0) * (.4 if share < .4 else .75 if share < .8 else .6)
    jaro = min((common / la + common / lb + 1) / 3, 1.0) if common else 0.0
    prefix = 0
    for x, y in zip(a[:4], b[:4]):
        if x != y:
            break
        prefix += 1
    return max(min(200.0 * common / (la + lb), 100.0), partial,
               100.0 * (jaro + .1 * prefix * (1 - jaro)))


# up to this many different values, every pair is compared; above it, only values
# that share a beginning or sound alike
_ALL_PAIRS = 700


def _pairs(prototypes, lat, nk):
    """Index pairs worth comparing, in a fixed order."""
    n = len(prototypes)
    if n <= _ALL_PAIRS:
        for i in range(n):
            for j in range(i + 1, n):
                yield i, j
        return
    blocks = defaultdict(list)
    for i, p in enumerate(prototypes):
        text = (lat[p] or nk[p]).replace(" ", "")
        keys = {("start", text[:3]), ("sound", soundex(text)), ("bones", phonetic_key(text)[:4]),
                ("sorted", " ".join(sorted(nk[p].split()))[:5]), ("acronym", _acronym(nk[p]) or text)}
        for key in keys:
            if key[1]:
                blocks[key].append(i)
    found = {(i, j) for members in blocks.values() if len(members) <= _ALL_PAIRS // 2
             for x, i in enumerate(members) for j in members[x + 1:]}
    yield from sorted(found)


# --------------------------------------------------------------------------- #
# Column-type inference + per-type policy
# --------------------------------------------------------------------------- #
# threshold  - fuzzy score (0..100) at/above which a pair is a candidate
# high_gap   - score >= threshold + high_gap and no safety flag -> HIGH
# abbrev     - allow acronym/prefix/alias edges
# translit   - allow cross-script / latinised edges
# conservative - person-name style: never above MEDIUM unless exact-after-latin
COLUMN_TYPES = {
    "country":      dict(threshold=86, high_gap=8,  abbrev=True,  translit=True,  conservative=False),
    "nationality":  dict(threshold=88, high_gap=8,  abbrev=True,  translit=True,  conservative=False),
    "region":       dict(threshold=90, high_gap=6,  abbrev=False, translit=True,  conservative=False),
    "city":         dict(threshold=88, high_gap=6,  abbrev=False, translit=True,  conservative=False),
    "currency":     dict(threshold=88, high_gap=6,  abbrev=True,  translit=True,  conservative=False),
    "language":     dict(threshold=88, high_gap=6,  abbrev=True,  translit=True,  conservative=False),
    "gender":       dict(threshold=80, high_gap=4,  abbrev=True,  translit=True,  conservative=False),
    "organization": dict(threshold=92, high_gap=6,  abbrev=True,  translit=False, conservative=False),
    "category":     dict(threshold=90, high_gap=6,  abbrev=False, translit=False, conservative=False),
    "product":      dict(threshold=91, high_gap=6,  abbrev=False, translit=False, conservative=False),
    "person_name":  dict(threshold=95, high_gap=99, abbrev=False, translit=True,  conservative=True),
    "generic":      dict(threshold=92, high_gap=6,  abbrev=False, translit=False, conservative=True),
}

_NAME_HINTS = {
    "country": r"countr|nation(?!al)|pays|بلد|دولة|الدولة",
    "nationality": r"nationalit|جنسية",
    "region": r"region|state|province|governorate|district|zone|محافظة|منطقة",
    "city": r"city|town|municipal|area|location|locality|neighbou?rhood|"
            r"quarter|place|مدينة|بلدة|حي|منطقة|شارع|عنوان",
    "currency": r"currency|ccy|عملة",
    "language": r"language|lang|لغة",
    "gender": r"gender|sex|الجنس|النوع",
    "organization": r"organi[sz]ation|company|employer|vendor|supplier|institut|شركة|مؤسسة|منظمة",
    "person_name": r"(^|_)(name|full[_ ]?name|first[_ ]?name|last[_ ]?name|"
                   r"customer|client|person|contact|owner|author)($|_)|اسم",
    "category": r"categor|type|class|segment|group|فئة|تصنيف",
    "product": r"product|item|sku|article|منتج|صنف",
}


def infer_column_type(column_name, sample_values):
    """(type, confidence) from the column name and a sample of its values."""
    name = (column_name or "").strip().lower()
    for ctype, pat in _NAME_HINTS.items():
        if re.search(pat, name):
            return ctype, 0.9

    norm = [basic_normalize(v) for v in sample_values if v not in (None, "")]
    norm = [v for v in norm if v][:400]
    if not norm:
        return "generic", 0.3

    ref = _reference()
    for ctype in ("country", "currency", "language"):
        hits = sum(1 for v in norm if ref.resolve(ctype, v, latinize(v)))
        if hits >= max(3, 0.4 * len(norm)):
            return ctype, 0.75
    gset = {"m", "f", "male", "female", "man", "woman", "homme", "femme",
            "ذكر", "انثى", "أنثى", "رجل", "امراة"}
    if norm and sum(1 for v in norm if v in gset) >= 0.6 * len(norm):
        return "gender", 0.8

    # No content-based person_name guess: a wrong guess silently disables
    # merging (person_name is conservative).  Real name columns should be named
    # (the name hint above catches them) or pinned via column_types.  Multi-word
    # values are still protected by the specificity guard even as "generic".
    return "generic", 0.4


# --------------------------------------------------------------------------- #
# Reference data (seed; superseded by pycountry when available)
# --------------------------------------------------------------------------- #
# Seed of common entities.  General-purpose: the Arab League in full + major
# world economies, each with ISO codes / aliases / an Arabic name where common.
_COUNTRY_SEED = [
    ("Lebanon", "LB", "LBN", ["leb", "the lebanese republic", "republic of lebanon"], ["لبنان", "الجمهورية اللبنانية"]),
    ("Syria", "SY", "SYR", ["syrian arab republic"], ["سوريا", "سورية"]),
    ("Jordan", "JO", "JOR", ["hashemite kingdom of jordan"], ["الاردن", "الأردن"]),
    ("Iraq", "IQ", "IRQ", ["republic of iraq"], ["العراق"]),
    ("Palestine", "PS", "PSE", ["state of palestine", "palestinian territories"], ["فلسطين"]),
    ("Egypt", "EG", "EGY", ["arab republic of egypt", "misr"], ["مصر"]),
    ("Saudi Arabia", "SA", "SAU", ["ksa", "kingdom of saudi arabia", "saudi"], ["السعودية", "المملكة العربية السعودية"]),
    ("United Arab Emirates", "AE", "ARE", ["uae", "emirates"], ["الامارات", "الإمارات", "الامارات العربية المتحدة"]),
    ("Kuwait", "KW", "KWT", ["state of kuwait"], ["الكويت"]),
    ("Qatar", "QA", "QAT", ["state of qatar"], ["قطر"]),
    ("Bahrain", "BH", "BHR", ["kingdom of bahrain"], ["البحرين"]),
    ("Oman", "OM", "OMN", ["sultanate of oman"], ["عمان", "سلطنة عمان"]),
    ("Yemen", "YE", "YEM", ["republic of yemen"], ["اليمن"]),
    ("Libya", "LY", "LBY", ["state of libya"], ["ليبيا"]),
    ("Tunisia", "TN", "TUN", ["tunisian republic"], ["تونس"]),
    ("Algeria", "DZ", "DZA", ["people's democratic republic of algeria"], ["الجزائر"]),
    ("Morocco", "MA", "MAR", ["kingdom of morocco", "maghreb"], ["المغرب"]),
    ("Mauritania", "MR", "MRT", [], ["موريتانيا"]),
    ("Sudan", "SD", "SDN", ["republic of the sudan"], ["السودان"]),
    ("Somalia", "SO", "SOM", ["federal republic of somalia"], ["الصومال"]),
    ("Djibouti", "DJ", "DJI", [], ["جيبوتي"]),
    ("Comoros", "KM", "COM", [], ["جزر القمر"]),
    ("United States", "US", "USA", ["u.s.", "u.s.a.", "usa", "america",
        "united states of america", "the states"], ["الولايات المتحدة", "امريكا", "أمريكا"]),
    ("United Kingdom", "GB", "GBR", ["uk", "u.k.", "great britain", "britain",
        "england"], ["المملكة المتحدة", "بريطانيا"]),
    ("France", "FR", "FRA", ["french republic"], ["فرنسا"]),
    ("Germany", "DE", "DEU", ["deutschland", "federal republic of germany"], ["المانيا", "ألمانيا"]),
    ("Italy", "IT", "ITA", ["italian republic", "italia"], ["ايطاليا", "إيطاليا"]),
    ("Spain", "ES", "ESP", ["kingdom of spain", "espana"], ["اسبانيا", "إسبانيا"]),
    ("Portugal", "PT", "PRT", [], ["البرتغال"]),
    ("Netherlands", "NL", "NLD", ["holland", "the netherlands"], ["هولندا"]),
    ("Belgium", "BE", "BEL", [], ["بلجيكا"]),
    ("Switzerland", "CH", "CHE", ["swiss confederation"], ["سويسرا"]),
    ("Sweden", "SE", "SWE", [], ["السويد"]),
    ("Norway", "NO", "NOR", [], ["النرويج"]),
    ("Denmark", "DK", "DNK", [], ["الدنمارك"]),
    ("Ireland", "IE", "IRL", [], ["ايرلندا", "أيرلندا"]),
    ("Greece", "GR", "GRC", ["hellenic republic"], ["اليونان"]),
    ("Turkey", "TR", "TUR", ["turkiye", "republic of turkey"], ["تركيا"]),
    ("Russia", "RU", "RUS", ["russian federation", "ussr"], ["روسيا"]),
    ("Ukraine", "UA", "UKR", [], ["اوكرانيا", "أوكرانيا"]),
    ("Poland", "PL", "POL", ["republic of poland"], ["بولندا"]),
    ("China", "CN", "CHN", ["people's republic of china", "prc"], ["الصين"]),
    ("Japan", "JP", "JPN", [], ["اليابان"]),
    ("South Korea", "KR", "KOR", ["korea", "republic of korea"], ["كوريا الجنوبية"]),
    ("India", "IN", "IND", ["republic of india", "bharat"], ["الهند"]),
    ("Pakistan", "PK", "PAK", ["islamic republic of pakistan"], ["باكستان"]),
    ("Bangladesh", "BD", "BGD", [], ["بنغلاديش"]),
    ("Indonesia", "ID", "IDN", [], ["اندونيسيا", "إندونيسيا"]),
    ("Iran", "IR", "IRN", ["islamic republic of iran", "persia"], ["ايران", "إيران"]),
    ("Israel", "IL", "ISR", ["state of israel"], ["اسرائيل", "إسرائيل"]),
    ("Canada", "CA", "CAN", [], ["كندا"]),
    ("Mexico", "MX", "MEX", ["united mexican states"], ["المكسيك"]),
    ("Brazil", "BR", "BRA", ["federative republic of brazil"], ["البرازيل"]),
    ("Argentina", "AR", "ARG", ["argentine republic"], ["الارجنتين", "الأرجنتين"]),
    ("Australia", "AU", "AUS", ["commonwealth of australia"], ["استراليا", "أستراليا"]),
    ("New Zealand", "NZ", "NZL", [], ["نيوزيلندا"]),
    ("South Africa", "ZA", "ZAF", ["rsa"], ["جنوب افريقيا", "جنوب أفريقيا"]),
    ("Nigeria", "NG", "NGA", ["federal republic of nigeria"], ["نيجيريا"]),
    ("Kenya", "KE", "KEN", [], ["كينيا"]),
    ("Ethiopia", "ET", "ETH", [], ["اثيوبيا", "إثيوبيا"]),
]

_CURRENCY_SEED = [
    ("US Dollar", "USD", ["usd", "us$", "dollar", "dollars", "$"]),
    ("Euro", "EUR", ["eur", "euros", "€"]),
    ("British Pound", "GBP", ["gbp", "pound", "pounds", "sterling", "£"]),
    ("Lebanese Pound", "LBP", ["lbp", "l.l.", "ll", "lira", "ليرة"]),
    ("Saudi Riyal", "SAR", ["sar", "riyal", "ريال"]),
    ("UAE Dirham", "AED", ["aed", "dirham", "درهم"]),
    ("Egyptian Pound", "EGP", ["egp", "جنيه"]),
    ("Japanese Yen", "JPY", ["jpy", "yen", "¥"]),
    ("Swiss Franc", "CHF", ["chf", "franc"]),
    ("Kuwaiti Dinar", "KWD", ["kwd", "dinar", "دينار"]),
]

_LANGUAGE_SEED = [
    ("Arabic", "ar", ["arabic", "arab", "عربي", "العربية"]),
    ("English", "en", ["english", "eng", "انجليزي", "الانجليزية"]),
    ("French", "fr", ["french", "fra", "francais", "فرنسي", "الفرنسية"]),
    ("Spanish", "es", ["spanish", "spa", "espanol"]),
    ("German", "de", ["german", "ger", "deu", "deutsch"]),
    ("Russian", "ru", ["russian", "rus"]),
    ("Chinese", "zh", ["chinese", "mandarin", "zho"]),
    ("Hindi", "hi", ["hindi", "hin"]),
    ("Turkish", "tr", ["turkish", "tur"]),
    ("Portuguese", "pt", ["portuguese", "por"]),
]

_GENDER_SEED = [
    ("Male", "M", ["m", "male", "man", "boy", "homme", "masculin", "ذكر", "رجل", "1"]),
    ("Female", "F", ["f", "female", "woman", "girl", "femme", "feminin", "انثى", "أنثى", "امراة", "2"]),
]


class _Reference:
    """Alias -> canonical lookup for the reference-backed column types."""

    def __init__(self):
        self._maps = {}
        self._canon = {}
        self._build("country", _COUNTRY_SEED, has_ar=True)
        self._build("currency", _CURRENCY_SEED, has_ar=False)
        self._build("language", _LANGUAGE_SEED, has_ar=False)
        self._build("gender", _GENDER_SEED, has_ar=False)
        self._maps["nationality"] = self._maps["country"]
        self._canon["nationality"] = self._canon["country"]
        if _pycountry is not None:      # pragma: no cover - env dependent
            self._augment_pycountry()

    def _add(self, ctype, alias, canonical):
        k = basic_normalize(alias)
        if k:
            self._maps.setdefault(ctype, {}).setdefault(k, canonical)

    def _build(self, ctype, seed, *, has_ar):
        self._canon.setdefault(ctype, set())
        for row in seed:
            if has_ar:
                name, iso2, iso3, aliases, ar = row
                extra = list(ar)
            else:
                name, iso2, aliases = row[0], row[1], row[2]
                iso3, extra = None, []
            self._canon[ctype].add(name)
            for a in [name, iso2, iso3, *aliases, *extra]:
                if a:
                    self._add(ctype, a, name)

    def _augment_pycountry(self):      # pragma: no cover
        for c in _pycountry.countries:
            name = getattr(c, "common_name", None) or c.name
            for a in (name, c.name, getattr(c, "official_name", None),
                      c.alpha_2, c.alpha_3):
                if a:
                    self._add("country", a, name)
            self._canon["country"].add(name)

    def resolve(self, ctype, norm_key, latin_key=""):
        m = self._maps.get(ctype)
        if not m:
            return None
        return m.get(norm_key) or (m.get(latin_key) if latin_key else None)

    def is_canonical(self, ctype, value):
        return value in self._canon.get(ctype, ())


_REFERENCE = None


def _reference():
    global _REFERENCE
    if _REFERENCE is None:
        _REFERENCE = _Reference()
    return _REFERENCE


# --------------------------------------------------------------------------- #
# Step 5 - abbreviation detection
# --------------------------------------------------------------------------- #
def _acronym(norm_key):
    toks = [t for t in _tokens(norm_key) if t not in _STOPWORDS]
    return "".join(t[0] for t in toks) if len(toks) >= 2 else ""


def _meaningful(tokens):
    return [t for t in tokens if t not in _STOPWORDS and len(t) >= 2]


def _is_abbrev_of(short_key, long_key, aggressive=False):
    """Is ``short_key`` a plausible abbreviation of ``long_key``?

    Conservative for multi-word targets: ``"leb"`` abbreviates ``"lebanon"`` but
    NOT ``"lebanon river"`` (it only covers the first word) - that must stay a
    distinct entity.  ``aggressive`` loosens it for a single-word target (any
    3+ char prefix, or a consonant-skeleton prefix).
    """
    long_toks = _meaningful(_tokens(long_key))
    s, l = short_key.replace(" ", ""), long_key.replace(" ", "")
    if not s or not l or len(s) >= len(l) or len(s) < 2:
        return False

    if len(long_toks) >= 2:
        # a genuine multi-word name: only its full acronym counts
        return _acronym(long_key) == s

    if l.startswith(s):                       # "leb" -> "lebanon"
        return True
    cons_l = "".join(c for c in l if c not in "aeiou")
    it = iter(l)                              # "lbnn" as a subsequence of "lebanon"
    if all(c in it for c in s) and len(s) / len(l) >= (0.25 if aggressive else 0.4):
        if s == cons_l or cons_l.startswith(s):
            return True
    # "lb"/"lbn" -> "lebanon" : a prefix of the consonant skeleton
    return aggressive and cons_l.startswith(s)


# --------------------------------------------------------------------------- #
# safety
# --------------------------------------------------------------------------- #
_ARABIC_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})


def _spelling(nk):
    """An Arabic key without the article and with one form of each letter."""
    word = nk.translate(_ARABIC_FORMS)
    return word[2:] if word.startswith("ال") and len(word) > 4 else word


def _is_variant(a, lat_a, count_a, b, lat_b, count_b):
    """Is this *clearly* the same word written differently?  Similar is not
    enough: "Maroun" and "Yaroun" are two villages.

    ``a`` / ``b`` are normalized keys, ``lat_*`` their latin forms.  Accepted:
    Arabic spelling forms; the same consonants in the same order ("Bayrut" /
    "Beyrouth", also across scripts); one typo in a word of five letters or more,
    unless both spellings are common.
    """
    words_a, words_b = a.split(), b.split()
    if len(words_a) > 1 and len(words_a) == len(words_b):
        latin_a, latin_b = lat_a.split(), lat_b.split()
        if len(latin_a) != len(words_a) or len(latin_b) != len(words_b):
            latin_a, latin_b = words_a, words_b
        return all(x == y or _is_variant(x, lx, count_a, y, ly, count_b)
                   for x, lx, y, ly in zip(words_a, latin_a, words_b, latin_b))
    a, b = a.replace(" ", ""), b.replace(" ", "")
    if a == b or _spelling(a) == _spelling(b):
        return True
    arabic = [bool(re.search("[\u0600-\u06ff]", x)) for x in (a, b)]
    la, lb = (lat_a or a).replace(" ", ""), (lat_b or b).replace(" ", "")
    bones = [phonetic_key(x.replace("w", "") if arabic[0] != arabic[1] else x) for x in (la, lb)]
    if bones[0] == bones[1] and len(bones[0]) >= 3:
        return True
    if arabic[0] != arabic[1] or a[:1] != b[:1] or any(c.isdigit() for c in a + b):
        return False
    if min(count_a, count_b) >= 5 and min(count_a, count_b) * 3 > max(count_a, count_b):
        return False                       # two established spellings: two things
    if min(len(a), len(b)) >= 5 and levenshtein(a, b) <= 1:
        swapped = [x for x in zip(a, b) if x[0] != x[1]] if len(a) == len(b) else []
        # one consonant for another makes a different word ("Ansar" / "Anjar")
        # more often than a typo, unless the word is long
        return (len(a) >= 8 or all(x in "aeiouy" and y in "aeiouy" for x, y in swapped))
    return (min(len(a), len(b)) >= 6 and min(map(len, bones)) >= 4
            and not any(arabic) and levenshtein(*bones) <= 1 and levenshtein(a, b) <= 3)


def _may_abbreviate(short, short_key, column_type):
    """Where no reference list confirms it, a short form must look like one."""
    return (column_type in ("country", "nationality", "currency", "language", "gender")
            or (len(short_key) <= 4 and (str(short).rstrip().endswith(".") or str(short).isupper()
                                         or not re.search("[aeiou]", short_key)
                                         and short_key.isascii())))


def _specificity_conflict(nk_a, tokens_a, nk_b, tokens_b):
    """True when one value clearly names a MORE SPECIFIC thing than the other,
    so they must not be merged automatically.

    Covers "Lebanon" vs "Lebanon River" (token superset) and "Leb" vs
    "Lebanon River" (a short form that only matches the first word).
    """
    ma, mb = _meaningful(tokens_a), _meaningful(tokens_b)
    sa, sb = set(ma), set(mb)

    # one token set is a strict subset of the other ("Lebanon" vs "Lebanon River")
    if sa and sb and sa != sb and (sa < sb or sb < sa):
        return True

    # both multi-word, same first word, different distinguishing word(s)
    # ("Lebanon River" vs "Lebanon County"; "United States" vs "United Kingdom")
    if len(ma) >= 2 and len(mb) >= 2 and ma[0] == mb[0] and sa != sb:
        return True

    # a single token vs a multi-word name.  Legitimate matches - a real
    # abbreviation ("US" -> "United States"), an exact-after-normalize hit, or
    # a reference match - all short-circuit before the fuzzy stage, so any
    # single-vs-multi pair still being weighed here ("Leb" / "LB" / "Lebnon"
    # vs "Lebanon River") is a specificity mismatch - UNLESS the single token
    # is just the multi-word one with the spaces removed ("newyork" / "new york").
    if (len(ma) <= 1 and len(mb) >= 2) or (len(mb) <= 1 and len(ma) >= 2):
        one = nk_a.replace(" ", "") if len(ma) <= 1 else nk_b.replace(" ", "")
        many = "".join(mb if len(ma) <= 1 else ma)
        return one != many
    return False


def _token_superset_flag(tokens_a, tokens_b):
    return _specificity_conflict(
        " ".join(tokens_a), tokens_a, " ".join(tokens_b), tokens_b
    )


# --------------------------------------------------------------------------- #
# canonical selection
# --------------------------------------------------------------------------- #
def _looks_abbreviation(value, norm_key):
    value = str(value)
    if len(norm_key.replace(" ", "")) <= 3:
        return True
    if not re.search(r"[aeiou]", latinize(value) or norm_key):
        return True
    if value.isupper() and len(value) <= 5:
        return True
    return False


def _is_latin(value):
    return bool(re.fullmatch(r"[\x00-\x7f]*", str(value)))


def _pick_canonical(members, counts, *, ref_form=None, verifier_form=None,
                    prefer_script="latin"):
    if ref_form:
        return ref_form
    if verifier_form and verifier_form in members:
        return verifier_form

    keys = {v: basic_normalize(v) for v in members}
    max_count = max((counts.get(v, 0) for v in members), default=1) or 1
    # "central" = closest to the other *full* spellings (a typo sits at the
    # edge; abbreviations are excluded so they don't drag the score).  Blended
    # with frequency, centrality dominant, so a typical common spelling wins.
    full = [v for v in members if not _looks_abbreviation(v, keys[v])] or members
    central = {}
    for v in members:
        peers = [o for o in full if o != v] or [o for o in members if o != v]
        central[v] = (sum(_ratio(keys[v], keys[o]) for o in peers)
                      / (len(peers) or 1))
    peak = max(central.values()) or 1.0
    blended = {
        v: (central[v] / peak) * (0.8 + 0.2 * counts.get(v, 0) / max_count)
        for v in members
    }

    def _casing_rank(v):
        s = str(v).strip()
        if s and not s.isupper() and not s.islower():
            return 0                       # natural mixed case - most readable
        if s[:1].isupper():
            return 1                       # Title / ALL CAPS
        return 2                           # all lower

    def _awkwardness(nk):
        # a run of 3+ consonants ("markting" -> "rkt") usually means a typo
        lat = latinize(nk) or nk
        return len(re.findall(r"[bcdfghjklmnpqrstvwxz]{3,}", lat))

    def key(v):
        return (
            0 if not _looks_abbreviation(v, keys[v]) else 1,    # full form first
            0 if (prefer_script == "latin") == _is_latin(v) else 1,
            _casing_rank(v),                                    # human-readable
            _awkwardness(keys[v]),                              # not a typo
            -round(blended[v], 4),                              # typical + common
            -len(keys[v]),                                      # then longest
            str(v),                                             # deterministic
        )

    return sorted(members, key=key)[0]


def _stars(members, counts, same, near, resolved, verifier_form):
    """Split a chain of look-alikes (A ~ B ~ C ~ D) into groups whose members are
    all similar to the group's own canonical value - not merely to each other's
    neighbours."""
    left = sorted(members, key=lambda v: (-counts.get(v, 0), -len(str(v)), str(v)))
    whole = len(left) <= 40
    while left:
        known = next((v for v in left if resolved.get(v)), None)
        if verifier_form in left:
            centre = verifier_form
        elif known is not None:
            centre = known
        else:
            centre = _pick_canonical(left, counts) if whole else left[0]
        core = {v for v in left if same.find(v) == same.find(centre)}
        reach = set().union(*(near[v] for v in core)) | core
        roots = {same.find(v) for v in reach}
        star = [v for v in left if same.find(v) in roots
                # two different known entities never share a group
                and not (resolved.get(v) and resolved.get(centre)
                         and resolved[v] != resolved[centre])]
        yield star
        taken = set(star)
        left = [v for v in left if v not in taken]


# --------------------------------------------------------------------------- #
# mapping cache
# --------------------------------------------------------------------------- #
class MappingCache:
    """Remembers verified group -> verdict so the verifier is asked once.

    Keyed by ``(column_type, sorted normalized members)`` - reused for future
    rows / datasets whenever the column type matches.
    """

    def __init__(self, path=None):
        self.path = path
        self._store = {}
        if path:
            try:
                with open(path, encoding="utf-8") as fh:
                    self._store = json.load(fh)
            except Exception:
                self._store = {}

    @staticmethod
    def _key(column_type, members):
        return column_type + "|" + "|".join(sorted(basic_normalize(m) for m in members))

    def get(self, column_type, members):
        return self._store.get(self._key(column_type, members))

    def put(self, column_type, members, verdict):
        self._store[self._key(column_type, members)] = verdict
        if self.path:
            try:
                with open(self.path, "w", encoding="utf-8") as fh:
                    json.dump(self._store, fh, ensure_ascii=False, indent=2)
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# the component
# --------------------------------------------------------------------------- #
_HIGH, _MEDIUM, _LOW = "high", "medium", "low"


def normalize_column(values, counts=None, *, column_name=None, column_type=None,
                     verifier=None, cache=None, apply="high", aggressive=False,
                     thresholds=None, config=None):
    """Normalize one column's distinct values.

    ``values``  - the distinct values (or the raw column; duplicates are fine).
    ``counts``  - optional ``{value: row_count}``; inferred from ``values`` if
                  omitted.
    ``verifier``- optional ``callable(column_name, column_type, members, context)``
                  returning ``{"same_entity", "canonical_value", "confidence",
                  "reason"}`` - consulted only for MEDIUM groups.
    ``cache``   - optional :class:`MappingCache`.
    ``apply``   - how aggressively to rewrite:
                  ``"high"``   (default) only deterministically-sure groups
                               (exact / reference / confirmed abbreviation) and
                               verifier-confirmed groups;
                  ``"medium"`` / ``"all"`` also auto-rewrite clear spelling and
                               transliteration variants (see _is_variant) - so
                               "Leb" and "لبنان" fold into "Lebanon"
                               everywhere - EXCEPT any group a verifier
                               explicitly rejected or that trips a safety rule
                               ("Lebanon" vs "Lebanon River" always stays split).

    Returns a dict with ``mapping`` (original -> canonical), ``confidences``,
    ``audit``, ``review``, and ``report`` (the stats block from the spec).
    """
    aggressive = aggressive or apply in ("medium", "all")
    if counts is None:
        counts = defaultdict(int)
        for v in values:
            if v is not None and str(v).strip() != "":
                counts[v] += 1
        counts = dict(counts)
    distinct = [v for v in counts if v is not None and str(v).strip() != ""]

    if column_type is None:
        column_type, _ = infer_column_type(column_name, distinct)
    # a LOCAL copy - never mutate the shared COLUMN_TYPES (would leak across
    # requests / race across the /clean-batch threads)
    policy = dict(COLUMN_TYPES.get(column_type, COLUMN_TYPES["generic"]))
    if aggressive and column_type not in ("person_name",):
        # "fuzz=true": look at more candidates (abbreviations, other scripts).
        # A candidate is merged only if it is clearly a spelling variant of the
        # group's canonical value (_is_variant, _stars); the rest is left for
        # review.  person_name stays conservative.
        policy = {**policy, "threshold": 78, "high_gap": 2,
                  "abbrev": True, "translit": True, "conservative": False}
    if thresholds and column_type in thresholds:
        try:
            policy = {**policy, "threshold": float(thresholds[column_type])}
        except (TypeError, ValueError):
            pass
    ref = _reference()

    nk = {v: basic_normalize(v) for v in distinct}
    lat = {v: latinize(v) for v in distinct}
    toks = {v: _tokens(nk[v]) for v in distinct}

    # ---- step 2: exact groups on the normalized key --------------------- #
    #     (values that normalize to "" - lone punctuation - are never grouped)
    by_key = defaultdict(list)
    for v in distinct:
        if nk[v]:
            by_key[nk[v]].append(v)
    uf = _UnionFind(distinct)
    edge_conf = {}           # frozenset(pair) -> (level, method, score, reason)

    def _connect(a, b, level, method, score, reason):
        pair = frozenset((a, b))
        cur = edge_conf.get(pair)
        rank = {_HIGH: 3, _MEDIUM: 2, _LOW: 1}
        if cur is None or rank[level] > rank[cur[0]]:
            edge_conf[pair] = (level, method, score, reason)
        if level == _HIGH:
            uf.union(a, b)

    for key, group in by_key.items():
        for other in group[1:]:
            _connect(group[0], other, _HIGH, "exact_normalize", 100.0,
                     "identical after case/space/punct/diacritic normalization")

    prototypes = [max(g, key=lambda v: counts.get(v, 0)) for g in by_key.values()]

    # ---- reference resolution per prototype ---------------------------- #
    resolved = {}
    if column_type in ("country", "nationality", "currency", "language", "gender"):
        for p in prototypes:
            resolved[p] = ref.resolve(column_type, nk[p], lat[p])

    # ---- steps 3-5: candidate edges between prototypes ---------------- #
    numbers = {p: re.findall(r"\d+", nk[p]) for p in prototypes}
    letters = {p: (_letters(nk[p]), frozenset(toks[p])) for p in prototypes}
    latin = {p: lat[p] or nk[p] for p in prototypes}
    latin_letters = ({p: (_letters(latin[p]), frozenset(_tokens(latin[p]))) for p in prototypes}
                     if policy["translit"] else {})
    floor = min(policy["threshold"], 70 if policy["translit"] else 101)
    for i, j in _pairs(prototypes, lat, nk):
        # (also when a chain already connects them: whether they belong together
        # is decided by their own similarity, see _stars)
        a, b = prototypes[i], prototypes[j]
        if numbers[a] != numbers[b]:
            continue                    # "Zone 1" and "Zone 2" are never one thing
        ceiling = _score_ceiling(nk[a], *letters[a], nk[b], *letters[b])
        if ceiling < floor and policy["translit"]:
            ceiling = _score_ceiling(latin[a], *latin_letters[a], latin[b], *latin_letters[b])
        if (ceiling < floor and lat[a] != lat[b]
                and not (resolved.get(a) and resolved.get(a) == resolved.get(b))
                and not (policy["abbrev"] and (
                    _is_abbrev_of(nk[a], nk[b], aggressive)
                    or _is_abbrev_of(nk[b], nk[a], aggressive)))):
            continue                # nothing below could connect these two
        unsafe = _token_superset_flag(toks[a], toks[b])

        # reference: authoritative in BOTH directions
        ra, rb = resolved.get(a), resolved.get(b)
        if ra and rb and ra == rb:
            # same canonical -> a real match, overrides the look-alike guard
            # ("USA" vs "United States")
            lvl = _MEDIUM if policy["conservative"] else _HIGH
            _connect(a, b, lvl, "reference",
                     100.0, f"both resolve to {ra!r} in the {column_type} reference")
            continue
        if ra and rb and ra != rb:
            # both known, different entities -> NEVER merge, whatever the
            # spelling similarity ("Male" vs "Female", "USD" vs "EUR",
            # "Lebanon" vs "Syria").  Skip every other check for this pair.
            continue

        # exact after latinization -> transliteration / accents
        if policy["translit"] and lat[a] and lat[a] == lat[b]:
            _connect(a, b, _LOW if unsafe else _HIGH, "transliteration_exact",
                     100.0, "identical once transliterated to Latin")
            continue

        # abbreviation
        if policy["abbrev"] and (_is_abbrev_of(nk[a], nk[b], aggressive)
                                 or _is_abbrev_of(nk[b], nk[a], aggressive)):
            short, long = (a, b) if len(nk[a]) < len(nk[b]) else (b, a)
            confirmed = bool(resolved.get(long)) or ref.is_canonical(
                column_type, long if isinstance(long, str) else "")
            # (otherwise it is just a shorter word: judged by its spelling below)
            if not aggressive or confirmed or _may_abbreviate(short, nk[short], column_type):
                lvl = _HIGH if (confirmed and not unsafe) else _MEDIUM
                _connect(a, b, _LOW if unsafe else lvl, "abbreviation",
                         90.0, f"{nk[short]!r} abbreviates {nk[long]!r}")
                continue

        # fuzzy: same script, and (for translit types) across scripts too
        score = _best_score(nk[a], nk[b])
        cross = 0.0
        if policy["translit"]:
            la, lb = lat[a] or nk[a], lat[b] or nk[b]
            if la and lb and la != lb:
                cross = _best_score(la, lb)
        score = max(score, cross)

        variant = not aggressive or policy["conservative"] or _is_variant(
            nk[a], lat[a], counts.get(a, 0), nk[b], lat[b], counts.get(b, 0))
        ca, cb = counts.get(a, 0), counts.get(b, 0)
        established = min(ca, cb) >= 5 and min(ca, cb) * 3 > max(ca, cb)
        if not variant and (score < 88 or established):
            continue        # not even worth a review: two common, different names
        if score >= policy["threshold"]:
            if policy["conservative"]:
                lvl = _LOW if (unsafe or score < 99) else _HIGH
            elif unsafe or not variant:
                lvl = _LOW
            elif score >= policy["threshold"] + policy["high_gap"]:
                lvl = _HIGH
            else:
                lvl = _MEDIUM
            _connect(a, b, lvl, "fuzzy", score,
                     f"similarity {score:.0f} (threshold {policy['threshold']})")
        elif (policy["translit"] and not unsafe and score >= 70
              and len(_tokens(nk[a])) == 1 and len(_tokens(nk[b])) == 1
              and min(len(nk[a]), len(nk[b])) >= 4):
            # single-token, cross-script / spelling-variant reading is
            # plausible ("Beirut" ~ "Bayrut", "لبنان" ~ "Lebanon") but too
            # weak to auto-merge -> verifier / review.  Multi-word values
            # stay on the strict threshold above.
            _connect(a, b,
                     _LOW if policy["conservative"] else _MEDIUM,
                     "transliteration_candidate", score,
                     "possible transliteration / spelling variant - "
                     "needs semantic verification")

    # ---- MEDIUM groups -> verifier (or review) ----------------------- #
    med_uf = _UnionFind(distinct)
    for pair, (level, *_rest) in edge_conf.items():
        if level == _MEDIUM:
            a, b = sorted(pair, key=str)
            med_uf.union(a, b)
    by_root = defaultdict(list)
    for v in distinct:
        by_root[med_uf.find(v)].append(v)
    med_groups = {root: group for root, group in by_root.items() if len(group) > 1}

    verified_canon, confirmed_groups = {}, []
    review = []
    for members in med_groups.values():
        members = sorted(members, key=lambda v: (-counts.get(v, 0), str(v)))
        # already unified at HIGH? then skip
        roots = {uf.find(m) for m in members}
        if len(roots) == 1 and len(members) > 1:
            continue
        verdict = cache.get(column_type, members) if cache else None
        if verdict is None and verifier is not None:
            try:
                verdict = verifier(column_name, column_type, list(members), {
                    "counts": {m: counts.get(m, 0) for m in members},
                    "reference_hits": {m: resolved.get(m) for m in members},
                })
            except Exception as exc:            # verifier unavailable / errored
                verdict = None
                review.append({"value": members[0],
                               "candidates": members[1:],
                               "confidence": 0.5,
                               "action": "review",
                               "reason": f"semantic verifier unavailable ({exc})"})
            if verdict is not None and cache is not None:
                cache.put(column_type, members, verdict)

        confirmed = bool(
            verdict and verdict.get("same_entity")
            and verdict.get("confidence", 0) >= 0.8
        )
        rejected = bool(verdict and not verdict.get("same_entity"))
        # apply="medium"/"all": auto-merge fuzzy matches too, unless a verifier
        # said no.  apply="high": only merge when a verifier confirmed.
        if confirmed or (aggressive and not rejected):
            canon = (verdict or {}).get("canonical_value")
            for m in members[1:]:
                uf.union(members[0], m)
            if confirmed:
                confirmed_groups.append(members)
            if canon:
                verified_canon[uf.find(members[0])] = canon
        else:
            reason = (verdict or {}).get("reason") or (
                "similar values in the MEDIUM band - not auto-merged")
            review.append({
                "value": members[0], "candidates": members[1:],
                "confidence": round(float((verdict or {}).get("confidence", 0.6)), 2),
                "action": "review", "reason": reason,
            })

    for pair, (level, method, score, reason) in edge_conf.items():
        if level == _LOW:
            a, b = sorted(pair, key=lambda v: (-counts.get(v, 0), str(v)))
            review.append({"value": a, "candidates": [b],
                           "confidence": round(score / 100.0, 2),
                           "action": "review", "reason": reason})

    # one review row per value: merge its candidates
    merged_review = {}
    for r in review:
        cur = merged_review.get(r["value"])
        if cur is None:
            merged_review[r["value"]] = {**r, "candidates": list(r["candidates"])}
        else:
            for c in r["candidates"]:
                if c not in cur["candidates"]:
                    cur["candidates"].append(c)
            cur["confidence"] = max(cur["confidence"], r["confidence"])
    review = sorted(merged_review.values(),
                    key=lambda r: -counts.get(r["value"], 0))

    # ---- assemble components -> canonical + mapping ----------------- #
    comps = defaultdict(list)
    for v in distinct:
        comps[uf.find(v)].append(v)

    # values that are the same thing beyond doubt always stay together
    same = _UnionFind(distinct)
    near = defaultdict(set)
    for pair, (level, method, *_rest) in edge_conf.items():
        if level == _LOW:
            continue
        a, b = sorted(pair, key=str)
        near[a].add(b)
        near[b].add(a)
        if method in ("exact_normalize", "reference", "transliteration_exact"):
            same.union(a, b)
    for group in confirmed_groups:
        for m in group[1:]:
            same.union(group[0], m)

    mapping, confidences, audit = {}, {}, []
    high_ct = med_ct = 0
    stars = ((root, star) for root, members in comps.items() if len(members) > 1
             for star in _stars(members, counts, same, near, resolved, verified_canon.get(root)))
    for root, members in stars:
        if len(members) < 2:
            continue
        ref_form = None
        r_vals = {resolved.get(m) for m in members if resolved.get(m)}
        if len(r_vals) == 1 and column_type != "nationality":
            # nationality reuses the country map only to GROUP ("Leb" / "Lebanese"
            # together); the canonical stays a real member ("Lebanese"), not the
            # country name ("Lebanon").
            ref_form = next(iter(r_vals))
        canon = _pick_canonical(
            members, counts, ref_form=ref_form,
            verifier_form=verified_canon.get(root),
        )
        for m in members:
            if m == canon:
                continue
            pair = frozenset((m, canon))
            info = edge_conf.get(pair)
            method = info[1] if info else "exact_normalize"
            score = (info[2] if info else 100.0) / 100.0
            level = info[0] if info else _HIGH
            if verified_canon.get(root):
                method, level, score = "semantic_verified", _HIGH, max(score, 0.9)
            mapping[m] = canon
            confidences[m] = round(score, 3)
            audit.append({
                "column": column_name, "original_value": m,
                "normalized_value": canon, "method": method,
                "confidence": round(score, 3),
            })
            if level == _MEDIUM:
                med_ct += 1
            else:
                high_ct += 1

    after = len({mapping.get(v, v) for v in distinct})
    report = {
        "column": column_name,
        "column_type": column_type,
        "unique_values_before": len(distinct),
        "unique_values_after": after,
        "values_normalized": len(mapping),
        "high_confidence": high_ct,
        "medium_confidence": med_ct,
        "requires_review": len(review),
        "mappings": dict(mapping),
    }
    return {
        "mapping": mapping,
        "confidences": confidences,
        "audit": audit,
        "review": review,
        "report": report,
        "column_type": column_type,
    }


class ValueNormalizer:
    """Reusable, Polars-friendly wrapper around :func:`normalize_column`."""

    def __init__(self, *, verifier=None, cache=None, column_types=None,
                 thresholds=None, apply="high", aggressive=False):
        self.verifier = verifier
        self.cache = cache
        self.apply = apply
        self.aggressive = aggressive
        self.column_types = column_types or {}
        # applied per call as a LOCAL policy override - the module-global
        # COLUMN_TYPES is never mutated (that would leak across requests and
        # race across threads).
        self.thresholds = thresholds or {}

    def normalize_column(self, values, **kw):
        kw.setdefault("verifier", self.verifier)
        kw.setdefault("cache", self.cache)
        kw.setdefault("apply", self.apply)
        kw.setdefault("aggressive", self.aggressive)
        kw.setdefault("thresholds", self.thresholds)
        return normalize_column(values, **kw)

    def normalize_frame(self, df, columns=None):
        """Apply to string columns; returns ``(new_df, {"columns": {...},
        "audit": [...], "review": [...]})``."""
        import polars as pl

        targets = columns or [
            c for c, dt in df.schema.items() if dt == pl.String
        ]
        out = df
        per_col, audit, review = {}, [], []
        for col in targets:
            if col not in df.columns or df[col].dtype != pl.String:
                continue
            vals = df[col].drop_nulls().to_list()
            if len(set(vals)) < 2:
                continue
            res = self.normalize_column(
                vals, column_name=col,
                column_type=self.column_types.get(col),
            )
            per_col[col] = res["report"]
            audit.extend(res["audit"])
            review.extend({**r, "column": col} for r in res["review"])
            if res["mapping"]:
                out = out.with_columns(
                    pl.col(col).replace_strict(
                        res["mapping"], default=pl.col(col),
                        return_dtype=pl.String,
                    ).alias(col)
                )
        return out, {"columns": per_col, "audit": audit, "review": review}

"""Dataset-agnostic cleaning / transformation engine.

This module contains NO knowledge of any particular dataset.  Every rule either
works from the data itself (profiling, type/role inference, statistics) or is
supplied by the caller through ``options``.  Domain knowledge - "column X must
be positive", "flag A must agree with text B", "derive total = a + b" - lives in
optional presets (see ``rulesets.py``) that are matched to a dataset and merged
into ``options`` before the engine runs.  With no preset, an unknown dataset is
profiled and cleaned entirely from its contents.

``clean_dataset`` runs in SIX phases, always in this order.  The kinds of work
are kept separate on purpose: nothing in DETECTION changes a value, nothing in
IMPUTATION drops a row, and TRANSFORMATION never runs before roles are inferred
and identifiers protected.

    PHASE 1  STRUCTURE       (never touches a cell value)
        1.1  standardize column names            -> snake_case
        1.2  add row_id  (a uuid per origin row, or the origin index -
             see the row_id_style option)
        1.3  drop 100%-empty columns
        1.4  column diagnostics (constant / high-null / duplicate) - report only

    PHASE 2  CLEANING        (normalize text, make "missing" explicit, profile)
        2.1  unicode-normalize -> collapse inner whitespace -> trim
        2.2  disguised missing text ("NULL", "-", "", punctuation-only) -> null
        2.3  PROFILE - infer a role for every column from its (now clean)
             contents: identifier | boolean | datetime | month_name | numeric |
             categorical | text | constant | empty  (see ``infer_column_roles``;
             a caller pins any role with the ``column_roles`` option)
        2.4  lock identifier columns  (from the profile; BEFORE any type change)

    PHASE 3  TRANSFORMATION  (shape & dtype; identifiers are skipped throughout)
        3.1  repair numeric text ("$1,234.50" -> 1234.50)
        3.2  downcast numeric text -> Int64 / Float64
        3.3  normalize booleans  ("yes"/"no"/... -> 0/1 or Boolean)
        3.4  month names -> 1..12
        3.5  parse date text -> Date / Datetime  (ambiguity reported; a row
             whose day/month is swapped vs the column's format is re-parsed)
        3.6  optional text casing
        3.7  optional fuzzy value matching: cluster / canonicalise look-alike
             spellings ("mohammad" ~ "mhmd"); see app/etl/fuzzy.py

    PHASE 4  DETECTION       (adds flag_* columns; may drop rows only for the
                              hard facts - empty rows, exact duplicates)
        4.1  categorical values vs expected set
        4.2  placeholder tokens ("Undefined", ...)         - NOT "Other"
        4.3  numeric range checks (impossible values)
        4.4  statistical outliers  (IQR, with MAD fallback - see _iqr_mad_bounds)
        4.5  cross-field logic + positive-sum rules
        4.6  drop fully-empty rows
        4.7  drop exact full-row duplicates
        4.8  flag near-duplicates  (see _near_duplicate_flags for the definition)

    PHASE 5  IMPUTATION + FINALIZE
        5.1  fill remaining missing values (one rule; overrides need a reason)
        5.2  build derived columns
        5.3  unify type-consistency groups + downcast all-integer floats
             (after 5.1 so a filled column can settle on Int64)
        5.4  flag_any + flag_count, column order
        5.5  assemble audit frame (removed rows) and change frame (old->new cells)
        5.6  self-check: row math reconciles, no dupes / undocumented nulls /
             inconsistent types remain

``clean_dataset`` returns ``(df, report, audit_df, changes_df)``.
"""

import itertools
import os
import re


_UUID_VARIANT = "89ab"


def _uuid4_batch(n):
    """``n`` random uuid4 strings, ~4x faster than ``[str(uuid.uuid4()) ...]``
    at scale (one ``os.urandom`` call, version/variant bits fixed inline)."""
    raw = os.urandom(16 * n)
    out = []
    push = out.append
    for i in range(0, 16 * n, 16):
        h = raw[i:i + 16].hex()
        push(f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-"
             f"{_UUID_VARIANT[raw[i + 8] & 3]}{h[17:20]}-{h[20:32]}")
    return out

import polars as pl


# The canonical order, exposed on every report as ``report["execution_order"]``.
PIPELINE_PHASES = [
    ("1 STRUCTURE", [
        "1.1 standardize column names",
        "1.2 add row_id",
        "1.3 drop empty columns",
        "1.4 column diagnostics (report only)",
    ]),
    ("2 CLEANING", [
        "2.1 unicode + whitespace normalization",
        "2.2 disguised missing -> null",
        "2.2b learned rules (validated, approved rule library)",
        "2.3 PROFILE: infer a role for every column from its contents "
        "(identifier / boolean / datetime / month_name / numeric / categorical "
        "/ text / constant / empty); caller can pin roles via column_roles",
        "2.4 lock identifier columns (out of transform / imputation / outliers)",
    ]),
    ("3 TRANSFORMATION", [
        "3.1 repair numeric text",
        "3.2 downcast numeric text",
        "3.3 normalize booleans",
        "3.4 month names -> numbers",
        "3.5 parse dates (incl. day/month-swap repair)",
        "3.6 text casing (optional)",
        "3.7 fuzzy value matching (optional): cluster / canonicalise "
        "look-alike spellings",
        "3.7b intelligent value normalization (optional): column-aware "
        "canonical mapping across case / script / abbreviation, with a review "
        "list for the uncertain",
        "3.8 unify type-consistency groups + integer downcast (runs in phase 5)",
    ]),
    ("4 DETECTION", [
        "4.1 categorical validation",
        "4.2 placeholder tokens",
        "4.3 numeric range checks",
        "4.4 statistical outliers (IQR / MAD)",
        "4.5 cross-field + positive-sum rules",
        "4.6 drop fully-empty rows",
        "4.7 drop exact duplicates",
        "4.8 flag near-duplicates",
    ]),
    ("5 IMPUTATION + FINALIZE", [
        "5.1 fill missing values",
        "5.2 derived columns",
        "5.3 unify type-consistency groups + integer downcast",
        "5.4 flag_any + flag_count",
        "5.5 audit frame + change frame",
        "5.6 self-check",
    ]),
]


class PipelineError(RuntimeError):
    """Raised when the pipeline's own before/after accounting does not add up.

    Carries the structured self-check result so the HTTP layer can show *which*
    checks failed (and what kind of failure each is) rather than a text blob:

        err.failed_checks -> [{"check", "title", "detail"}, ...]   (only failures)
        err.validation    -> the full report["validation"] dict
    """

    def __init__(self, message, *, failed_checks=None, validation=None):
        super().__init__(message)
        self.failed_checks = failed_checks or []
        self.validation = validation


# Human-readable "type of error" for every self-check (shown in the UI).
_CHECK_TITLES = {
    "row_count_reconciles": "Row accounting mismatch",
    "no_exact_duplicates": "Duplicate rows still present",
    "no_undocumented_nulls": "Unexplained missing values",
    "column_type_consistency": "Inconsistent column types",
    "no_integer_float_columns": "Whole-number column left as a float",
    "numeric_columns_are_numeric": "Numeric column is still text",
    "date_columns_are_dates": "Date column was not parsed to a date type",
    "identifiers_protected": "Identifier column was modified",
    "no_nulls_remain": "Missing values still present after imputation",
    "every_dropped_row_has_reason": "A dropped row has no recorded reason",
}


def _check_title(name):
    return _CHECK_TITLES.get(name) or name.replace("_", " ").capitalize()


# --------------------------------------------------------------------------- #
# Tokens that stand in for "no value" but are stored as literal text.
# --------------------------------------------------------------------------- #
DEFAULT_NULL_TOKENS = [
    "NULL", "null", "Null",
    "NA", "N/A", "n/a", "na", "N/a",
    "NaN", "nan",
    "None", "none",
    "nil", "NIL",
    "-", "--", "---", "?", "??",
    "#N/A", "#NA", "#VALUE!", "#REF!",
]

# Softer placeholders: not universally "missing" (meal="Undefined" has a
# documented meaning in the hotel dataset) so they are *flagged* by default
# rather than nulled.  Flip ``placeholder_action`` to "null" to fold them into
# the normal missing-value rule.
#
# NOTE: "Other" is deliberately NOT here.  "Other" is a legitimate category in
# most datasets (it means "none of the above", not "unknown"), so treating it as
# a placeholder - even just flagging it - would be wrong.  Add it via the
# ``placeholder_tokens`` option if a specific dataset really uses it that way.
DEFAULT_PLACEHOLDER_TOKENS = [
    "Undefined", "undefined", "UNDEFINED",
    "Unknown", "unknown", "UNKNOWN",
    "Not Specified", "not specified", "Not specified",
    "Not Available", "not available", "N.A.",
    "TBD", "tbd", "To be determined",
    "unspecified", "Unspecified",
]

# Hard junk that is *never* a real value.  In a column the profiler tags as
# NUMERIC or DATETIME these become null (case-insensitive) BEFORE type coercion
# and BEFORE imputation, so `ERROR`/`UNKNOWN` never survive inside a numeric or
# date column.  In text / categorical columns they are left alone (there,
# "Unknown" follows the placeholder policy).
DEFAULT_NUMERIC_JUNK_TOKENS = [
    "ERROR", "ERR", "#ERROR!", "#ERROR",
    "UNKNOWN", "UNK", "N/A", "NA", "N.A.", "NAN", "NULL", "NONE", "NIL",
    "MISSING", "MISSING VALUE", "NO DATA", "NODATA", "NOT AVAILABLE",
    "NOT RECORDED", "UNDEFINED", "TBD", "PENDING", "?", "??", "---", "--", "-",
    "INF", "+INF", "-INF", "INFINITY",
    "#DIV/0!", "#VALUE!", "#NAME?", "#REF!", "#N/A", "#NUM!", "#NULL!",
]

FILL_STRATEGIES = ("median", "mean", "mode", "constant", "skip")
TEXT_CASES = ("lower", "upper", "title")
ROW_ACTIONS = ("flag", "null", "drop")

# Roles the profiler can assign (phase 1.5).  ``ignore`` is caller-only: it tells
# the engine to leave the column completely alone.
COLUMN_ROLES = (
    "identifier", "boolean", "datetime", "month_name", "numeric",
    "categorical", "text", "constant", "empty", "ignore",
)

TEXT_CASE_FUNCTIONS = {
    "lower": lambda expr: expr.str.to_lowercase(),
    "upper": lambda expr: expr.str.to_uppercase(),
    "title": lambda expr: expr.str.to_titlecase(),
}

UNICODE_FORMS = (None, "NFC", "NFD", "NFKC", "NFKD")
BOOLEAN_AS = ("int", "bool")

BOOLEAN_TRUE_DEFAULT = ["true", "t", "yes", "y"]
BOOLEAN_FALSE_DEFAULT = ["false", "f", "no", "n"]

MONTH_NAME_TO_NUMBER = {}
for _i, _m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1
):
    MONTH_NAME_TO_NUMBER[_m] = _i
    MONTH_NAME_TO_NUMBER[_m[:3]] = _i

# Column-name hints.
_ID_NAME_RE = re.compile(
    r"(^|_)(id|ids|uuid|guid|code|codes|key|ref|no|num|number|phone|mobile|"
    r"msisdn|tel|fax|postal|postcode|zip|zipcode|account|acct|sku|isbn|ssn|"
    r"vin|imei|iban)($|_)",
    re.I,
)
_DATE_NAME_RE = re.compile(
    r"(^date$|_date$|^date_|_date_|datetime|date_time|timestamp|_dt$|_ts$)", re.I
)

# Formats tried (in addition to Polars' own inference) when parsing date text.
_DATE_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y",
    "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y", "%Y%m%d", "%d %b %Y", "%d %B %Y",
)

# Internal columns that must never be treated as data (deduplication, outlier
# detection, categorical checks, ...).
_ROW_ID = "__row_id"
_DROP_REASON = "__drop_reason"


DEFAULT_OPTIONS = {
    # -- structural -------------------------------------------------------- #
    "standardize_columns": True,
    "trim_whitespace": True,
    "keep_row_id": True,                  # keep an origin id on every clean row
    # "uuid"  -> row_id is a random uuid4 string (cleaned frame, audit & change
    #            logs all use the SAME uuid for a given origin row)
    # "index" -> row_id is the 0-based origin row number (Int)
    "row_id_style": "uuid",
    "add_flag_any": True,                 # add a combined `flag_any` column

    # -- structural column cleanup + diagnostics -------------------------- #
    "drop_empty_columns": True,           # a column that is 100% missing
    "drop_constant_columns": False,       # single-value column (report by default)
    "high_null_ratio": 0.9,              # columns above this are reported
    "report_duplicate_columns": True,

    # -- text normalization --------------------------------------------- #
    "collapse_whitespace": True,          # "a   b" -> "a b"
    "unicode_normalize": "NFKC",          # None to disable

    # -- learned rules (app/etl/rules.py) ---------------------------------- #
    # approved rules to apply before profiling; supplied by app/io.py from the
    # rule library, never by an HTTP caller
    "learned_rules": [],
    # report residual problems no rule covers (report["unknown_issues"])
    "detect_unknown_issues": False,

    # -- column-role profiling (phase 1.5) ---------------------------------- #
    "role_inference": True,
    "column_roles": {},                  # {col: role} - pin a column's role
    "categorical_max_distinct": 200,     # <= this many distinct -> categorical
    "categorical_max_distinct_frac": 0.5,  # AND distinct/rows <= this
    "text_min_avg_len": 40,              # longer average string -> free text
    # roles are structural - infer them from the first N rows on large inputs
    # (0 = always use the whole frame)
    "profile_sample_rows": 20_000,

    # -- identifier columns (never imputed / downcast / outlier-flagged) - #
    "auto_detect_ids": True,
    "id_unique_ratio": 0.95,
    "id_min_rows": 20,
    "id_columns": [],                    # force these to be treated as ids

    # -- numeric text repair ------------------------------------------- #
    "clean_numeric_text": True,           # "$1,234.5" / "1 234,5" -> number
    "numeric_strip_chars": "$€£¥₹%,'  ",

    # junk that becomes null inside NUMERIC / DATETIME columns before coercion
    "numeric_junk_tokens": DEFAULT_NUMERIC_JUNK_TOKENS,
    # coerce a numeric-role text column to a real number even if a few values do
    # not parse (they become null and are logged) - "no strings in a numeric col"
    "coerce_numeric": True,
    # a text column is treated as NUMERIC when at least this fraction of its
    # non-null, non-junk values parse as a number
    "numeric_min_parse_ratio": 0.6,

    # -- boolean normalization --------------------------------------------- #
    "normalize_booleans": True,
    "boolean_as": "int",                 # "int" (0/1 Int8) | "bool"
    "boolean_true_tokens": BOOLEAN_TRUE_DEFAULT,
    "boolean_false_tokens": BOOLEAN_FALSE_DEFAULT,
    # Fraction of non-null values that must be a recognized true/false token for
    # the column to be treated as boolean.  1.0 (default) => a column with ANY
    # other value is left untouched as text (no silent data loss).  Below 1.0,
    # the column is converted and the unrecognized values are handled per
    # ``boolean_invalid_action``.
    "boolean_min_ratio": 1.0,
    "boolean_invalid_action": "null",    # "null" | "skip" (leave column as text)

    # -- date / time parsing --------------------------------------------- #
    "parse_dates": True,
    "date_columns": None,                # None = auto (profiler, by content) |
                                         # [] = off | [names] = exactly these
    "date_min_parse_ratio": 0.7,
    "date_ambiguity_report_ratio": 0.5,  # a rival format matching >= this share
                                         # of the winner's rows is reported
    "month_name_columns": None,          # None = auto (profiler) | [] = off |
                                         # [names] = exactly these
    # A row like "05-25-2026" in an otherwise "DD-MM-YYYY" column is a day/month
    # swap: it fails the column's format but parses cleanly with the two fields
    # exchanged.  ON by default - it only ever recovers values that would
    # otherwise become null, and each fix is logged (report["date_swaps_repaired"]).
    "date_dm_swap_repair": True,
    # For rows where day AND month are both <= 12 the DD/MM vs MM/DD reading
    # genuinely can't be told apart; opt in to mark them for review with
    # flag_date_ambiguous_<col> (report["date_ambiguous_rows"]).
    "flag_ambiguous_dm_dates": False,

    # -- domain plugins (empty => pure dataset-agnostic mode) ----------- #
    # {name: {"requires": [...], "description": str, "mask": callable}}
    "cross_field_validators": {},
    # {name: {"requires": [...], "output": str, "expr": callable}}
    "derivations": {},

    # -- derived columns to activate (names from "derivations") -------- #
    "derive_columns": [],

    # -- missing values (ONE rule for everyone; overrides need a reason) --- #
    "empty_to_null": True,
    "null_tokens": DEFAULT_NULL_TOKENS,
    "fill_missing": True,
    # "median" | "mean" | "auto" (mean when |skew| < skew_threshold, else median)
    "fill_numeric_strategy": "auto",
    "skew_threshold": 1.0,
    "missing_string_fill": "Unknown",     # the uniform rule for text columns
    "fill_strategy": {},                  # column -> {"strategy","value","reason"}
    "require_fill_reason": False,         # raise if an override omits "reason"
    # 100%-clean mode: after the normal fill, backfill EVERY remaining null so
    # the output has no missing values (numeric -> median/mean, date -> median
    # date, boolean -> mode, text/id -> mode / "Unknown").  A `no_nulls_remain`
    # self-check then guarantees it.
    "impute_all": True,

    # -- placeholders / categoricals ------------------------------------------ #
    "placeholder_tokens": DEFAULT_PLACEHOLDER_TOKENS,
    "placeholder_action": "flag",         # "flag" | "null" | "ignore"
    "expected_categories": {},            # column -> [allowed values]
    "unexpected_category_action": "flag",  # "flag" | "null" | "drop"

    # -- typing ---------------------------------------------------------------- #
    "downcast_numeric_strings": True,
    "downcast_exclude": [],
    "type_consistency_groups": [],        # [[col, col, ...], ...] -> one dtype
    "integer_downcast": True,             # all-integer float column -> Int64
    "text_case": None,
    "text_case_columns": None,

    # -- fuzzy value matching (opt-in; "mohammad" ~ "mhmd") ---------------- #
    # None / False = off | "flag" = cluster look-alike spellings and add
    # flag_fuzzy_<col> | "canonical" = also rewrite every variant to the
    # cluster's most common spelling.  Details: app/etl/fuzzy.py.
    "fuzzy_dedupe": None,
    # None = auto (every categorical-role String column) | [] = off |
    # [names] = exactly these
    "fuzzy_columns": None,
    "fuzzy_similarity_threshold": 0.90,  # Jaro-Winkler bar for linking a pair
    "fuzzy_max_distinct": 5000,          # skip a column with more distinct values
    "fuzzy_max_block": 500,              # skip a Soundex/skeleton block this big
    "fuzzy_min_cluster_rows": 2,         # ignore clusters covering fewer rows

    # -- intelligent value normalization (opt-in; app/etl/normalize.py) --- #
    # None / False = off.  A dict turns it on:
    #   {"columns": None | [names],           # None = auto (categorical String)
    #    "column_types": {col: "country"|"city"|"person_name"|...},
    #    "thresholds":  {"country": 86, ...},  # per-type fuzzy score override
    #    "apply": "high" | "medium",           # "medium" also rewrites the fuzzy
    #                                          # / transliteration matches
    #                                          # ("Leb"/"لبنان" -> "Lebanon")
    #    "propagate": <bool>,                  # apply a learned mapping to every
    #                                          # other column of the same type
    #                                          # (default: True when apply!=high)
    #    "verifier": None | "ollama" | callable,   # semantic step 6 (optional)
    #    "cache_path": None | "mappings.json"}
    # Basic-normalize -> exact -> fuzzy -> transliteration -> abbreviation ->
    # (optional) semantic verify -> canonical mapping.  A group that trips a
    # safety rule ("Lebanon" vs "Lebanon River") is NEVER auto-merged; it lands
    # in report["value_normalization"][col]["review"].
    "value_normalization": None,
    # age grouping: None, or a resolved range spec
    #   {"label": str, "source": None|str, "lo": int|None, "hi": int|None,
    #    "hi_inclusive": bool}
    # -> bins the age column into a String column `age_group` holding the LABEL
    # of the matching range (first match wins), or `age_group_out_value` when no
    # range matches.  ``age_groups`` is a list of
    # ``{"label", "lo", "hi", "hi_inclusive"}`` resolved by the caller from a
    # text reference file (see app/groups.py and main.py's /groups route).  The
    # original age column is left untouched.
    "age_groups": None,
    # value for an age that matches no range (and for a missing age):
    #   None    -> null       (default)
    #   "N/A"   -> the literal string "N/A"
    "age_group_out_value": None,

    # gender classification (opt-in): add a String column `age_gender_group`
    # from the EXISTING gender column value + age -
    #   Woman / Girl  (gender is female, age >= 18 / < 18)
    #   Man   / Boy   (gender is male,   age >= 18 / < 18)
    #   Unknown       (gender missing / not female or male)
    # Uses the recorded gender value, never the person's name.  The original
    # age / gender columns are left untouched.
    "classify_gender": False,

    # one-switch shortcut: fuzz=True  ==  value_normalization with
    # apply="medium" + propagate=True over every categorical column, so
    # look-alike values in a column collapse to one canonical word.  An
    # explicit value_normalization dict still wins, key by key.
    "fuzz": False,

    # -- numeric ranges (impossible values) --------------------------------- #
    "non_negative_columns": [],
    "min_values": {},
    "max_values": {},
    "out_of_range_action": "flag",        # "flag" | "null" | "drop"

    # -- generic outlier detection (uniform across every numeric column) ---- #
    #    Exact algorithm: see _iqr_mad_bounds.
    "outlier_detection": "iqr",           # "iqr" | "none"
    "outlier_action": "flag",             # "flag" | "null" | "drop"
    "outlier_iqr_multiplier": 3.0,        # k in  Q1-k*IQR .. Q3+k*IQR
    "outlier_quantile_interpolation": "linear",  # pinned for reproducibility
    "outlier_exclude": [],
    "outlier_min_unique": 20,             # skip low-cardinality cols (flags/years)

    # -- cross-field logic --------------------------------------------------- #
    "require_positive_sum": [],           # legacy [[col, ...], ...]
    "positive_sum_rules": [],             # [{"name","columns","action","reason"}]
    "positive_sum_action": "flag",        # default action for the rules above
    "cross_field_rules": [],              # names from "cross_field_validators"
    "cross_field_action": "flag",

    # -- duplicates -------------------------------------------------------- #
    "drop_empty_rows": True,
    "drop_duplicates": True,
    "flag_near_duplicates": True,
    # A row is a near-duplicate when some other row is equal to it on every
    # comparison column except AT MOST this many (nulls compared equal; exact
    # duplicates already removed).  Comparison columns = all data columns.
    "near_duplicate_max_differing": 1,
    "near_duplicate_max_rows": 250_000,   # skip the scan above this many rows
    "near_duplicate_max_columns": 60,
    "near_duplicate_max_combos": 4_000,   # cap on held-out column combinations

    # -- audit trail ----------------------------------------------------- #
    "record_cell_changes": True,          # emit a row_id/column/old/new/reason log
    "cell_changes_max": 500_000,          # truncate the change log above this

    # -- pipeline self-check --------------------------------------------------- #
    "validate_result": True,
    "strict_validation": True,            # raise PipelineError if the math fails

    # -- declarative schema validation (pandera; advisory, never blocks) ----- #
    # An independent cross-check: a DataFrameSchema is derived purely from the
    # effective options + this run's report, and the cleaned frame is validated
    # against it.  Failures land in report["schema_validation"]; nothing is ever
    # raised or dropped because of them (see app/etl/schema.py).
    "schema_validation": True,
    "schema_validation_max_cases": 100,   # sample of failing rows kept in report
}


# --------------------------------------------------------------------------- #
# Option handling
# --------------------------------------------------------------------------- #
def _normalize_fill_strategy(raw):
    """column -> {"strategy", "value", "reason"} - accepts the legacy forms."""
    out = {}
    for column, spec in (raw or {}).items():
        if isinstance(spec, str):
            if spec not in FILL_STRATEGIES or spec == "constant":
                raise ValueError(
                    f"Invalid fill_strategy for {column!r}: {spec!r}. "
                    f'Expected one of {["median", "mean", "mode", "skip"]} or '
                    '{"strategy": "constant", "value": <v>, "reason": <text>}.'
                )
            out[column] = {"strategy": spec, "value": None, "reason": None}
        elif isinstance(spec, dict) and set(spec) == {"constant"}:  # legacy
            out[column] = {
                "strategy": "constant", "value": spec["constant"], "reason": None
            }
        elif isinstance(spec, dict) and "strategy" in spec:
            strategy = spec["strategy"]
            if strategy not in FILL_STRATEGIES:
                raise ValueError(
                    f"Invalid fill_strategy for {column!r}: strategy must be "
                    f"one of {list(FILL_STRATEGIES)}."
                )
            if strategy == "constant" and "value" not in spec:
                raise ValueError(
                    f"fill_strategy for {column!r}: a constant fill needs a "
                    '"value".'
                )
            out[column] = {
                "strategy": strategy,
                "value": spec.get("value"),
                "reason": spec.get("reason"),
            }
        else:
            raise ValueError(
                f"Invalid fill_strategy for {column!r}: {spec!r}."
            )
    return out


def _normalize_positive_sum_rules(resolved):
    rules = []
    for index, group in enumerate(resolved["require_positive_sum"] or []):
        rules.append({
            "name": f"group_{index + 1}",
            "columns": list(group),
            "action": resolved["positive_sum_action"],
            "reason": "row total of these columns must be greater than zero",
        })
    for rule in resolved["positive_sum_rules"] or []:
        rules.append({
            "name": rule["name"],
            "columns": list(rule["columns"]),
            "action": rule.get("action", resolved["positive_sum_action"]),
            "reason": rule.get("reason", "row total must be greater than zero"),
        })
    return rules


def _resolve_options(options):
    resolved = dict(DEFAULT_OPTIONS)

    if options:
        unknown = set(options) - set(DEFAULT_OPTIONS)
        if unknown:
            raise ValueError(f"Unknown clean_dataset options: {sorted(unknown)}")
        resolved.update(options)

    if resolved["text_case"] is not None and resolved["text_case"] not in TEXT_CASES:
        raise ValueError(
            f"Invalid text_case: {resolved['text_case']!r}. "
            f"Expected one of {list(TEXT_CASES)}."
        )

    for key in (
        "out_of_range_action", "outlier_action", "unexpected_category_action",
        "positive_sum_action", "cross_field_action",
    ):
        if resolved[key] not in ROW_ACTIONS:
            raise ValueError(
                f"Invalid {key}: {resolved[key]!r}. Expected one of {list(ROW_ACTIONS)}."
            )

    if resolved["placeholder_action"] not in ("flag", "null", "ignore"):
        raise ValueError(
            f"Invalid placeholder_action: {resolved['placeholder_action']!r}."
        )
    if resolved["fill_numeric_strategy"] not in ("median", "mean", "auto"):
        raise ValueError(
            f"Invalid fill_numeric_strategy: {resolved['fill_numeric_strategy']!r} "
            "(expected 'median', 'mean' or 'auto')."
        )
    if resolved["outlier_detection"] not in ("iqr", "none"):
        raise ValueError(
            f"Invalid outlier_detection: {resolved['outlier_detection']!r}."
        )
    if resolved["boolean_as"] not in BOOLEAN_AS:
        raise ValueError(f"Invalid boolean_as: {resolved['boolean_as']!r}.")
    if resolved["boolean_invalid_action"] not in ("null", "skip"):
        raise ValueError(
            f"Invalid boolean_invalid_action: {resolved['boolean_invalid_action']!r}."
        )
    if not 0.0 < resolved["boolean_min_ratio"] <= 1.0:
        raise ValueError("boolean_min_ratio must be in (0, 1].")
    if resolved["row_id_style"] not in ("uuid", "index"):
        raise ValueError(
            f"row_id_style must be 'uuid' or 'index' (got {resolved['row_id_style']!r})."
        )
    ag = resolved["age_groups"]
    if ag is not None:
        if not isinstance(ag, list) or not all(isinstance(r, dict) for r in ag):
            raise ValueError("age_groups must be None or a list of range dicts.")
        for r in ag:
            if not r.get("label"):
                raise ValueError("each age_groups entry needs a 'label'.")
            if r.get("lo") is None and r.get("hi") is None:
                raise ValueError(
                    f"age_groups entry {r.get('label')!r} needs 'lo' and/or 'hi'."
                )
    ov = resolved["age_group_out_value"]
    if ov is not None and not isinstance(ov, str):
        raise ValueError("age_group_out_value must be None or a string.")
    if not isinstance(resolved["classify_gender"], bool):
        raise ValueError("classify_gender must be true or false.")
    if resolved["fuzzy_dedupe"] not in (None, False, "flag", "canonical"):
        raise ValueError(
            "fuzzy_dedupe must be None, 'flag' or 'canonical' "
            f"(got {resolved['fuzzy_dedupe']!r})."
        )
    if not 0.0 < resolved["fuzzy_similarity_threshold"] <= 1.0:
        raise ValueError("fuzzy_similarity_threshold must be in (0, 1].")
    # `fuzz: true` is the one-switch shortcut: aggressively normalize every
    # categorical column so look-alike values become one canonical word
    # (case / spacing / accents / Arabic / abbreviation / transliteration /
    # typo), applied across every column of the same kind.  Safety rules still
    # hold ("Lebanon" never absorbs "Lebanon River").
    if resolved["fuzz"]:
        base = resolved["value_normalization"]
        base = {} if base in (None, False, True) else dict(base)
        base.setdefault("apply", "medium")
        base.setdefault("propagate", True)
        base.setdefault("aggressive", True)
        resolved["value_normalization"] = base

    vn = resolved["value_normalization"]
    if vn not in (None, False, True) and not isinstance(vn, dict):
        raise ValueError(
            "value_normalization must be None, True, or a config dict."
        )
    if isinstance(vn, dict) and vn.get("apply", "high") not in ("high", "medium", "all"):
        raise ValueError(
            "value_normalization['apply'] must be 'high' or 'medium' "
            f"(got {vn.get('apply')!r})."
        )
    if resolved["unicode_normalize"] not in UNICODE_FORMS:
        raise ValueError(
            f"Invalid unicode_normalize: {resolved['unicode_normalize']!r}. "
            f"Expected one of {list(UNICODE_FORMS)}."
        )
    if resolved["outlier_quantile_interpolation"] not in (
        "nearest", "linear", "lower", "higher", "midpoint",
    ):
        raise ValueError(
            "Invalid outlier_quantile_interpolation: "
            f"{resolved['outlier_quantile_interpolation']!r}."
        )
    if resolved["near_duplicate_max_differing"] < 1:
        raise ValueError("near_duplicate_max_differing must be >= 1.")
    if int(resolved["schema_validation_max_cases"]) < 0:
        raise ValueError("schema_validation_max_cases must be >= 0.")

    validators = resolved["cross_field_validators"] or {}
    for name in resolved["cross_field_rules"] or []:
        if name not in validators:
            raise ValueError(
                f"Unknown cross_field rule: {name!r}. Supplied validators: "
                f"{sorted(validators)}."
            )
    derivations = resolved["derivations"] or {}
    for name in resolved["derive_columns"] or []:
        if name not in derivations:
            raise ValueError(
                f"Unknown derive_columns entry: {name!r}. Supplied derivations: "
                f"{sorted(derivations)}."
            )

    bad_roles = set(resolved["column_roles"].values()) - set(COLUMN_ROLES)
    if bad_roles:
        raise ValueError(
            f"Invalid column_roles: {sorted(bad_roles)}. "
            f"Expected one of {list(COLUMN_ROLES)}."
        )

    resolved["fill_strategy"] = _normalize_fill_strategy(resolved["fill_strategy"])
    resolved["_positive_sum_rules"] = _normalize_positive_sum_rules(resolved)
    return resolved


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _standardize_name(name):
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _data_columns(df):
    """Every column that carries real data (no internals, no indicator columns)."""
    return [
        column
        for column in df.columns
        if column not in (_ROW_ID, _DROP_REASON)
        and not column.startswith("flag_")
    ]


def _string_columns(df):
    return [c for c in _data_columns(df) if df[c].dtype == pl.String]


_AGE_COL_RE = re.compile(r"(^|_)age($|_)", re.I)


def _find_age_column(df):
    """The numeric column that holds a person's age (name contains 'age',
    e.g. ``age`` / ``patient_age``; never ``age_group``)."""
    for c in _data_columns(df):
        if (c != "age_group" and df[c].dtype.is_numeric()
                and _AGE_COL_RE.search(c) and "group" not in c.lower()):
            return c
    return None


_GENDER_COL_RE = re.compile(r"(^|_)(gender|sex)($|_)|الجنس|النوع", re.I)

_GENDER_FEMALE_TOKENS = frozenset({
    "f", "female", "females", "woman", "women", "girl", "girls", "w",
    "fem", "femme", "mujer", "feminine", "أنثى", "انثى", "انثي", "أنثي",
})
_GENDER_MALE_TOKENS = frozenset({
    "m", "male", "males", "man", "men", "boy", "boys",
    "masculine", "homme", "hombre", "ذكر", "ذكور",
})


def _find_gender_column(df):
    """The column that records a person's gender (name contains 'gender' /
    'sex' / الجنس / النوع); never an id-shaped column."""
    for c in _data_columns(df):
        if _GENDER_COL_RE.search(c) and not _ID_NAME_RE.search(c):
            return c
    return None


_GENDER_STRIP_RE = re.compile(r"[^a-z؀-ۿ]")


def _gender_token(value):
    """Normalise a recorded gender value to ``"f"`` / ``"m"`` / ``None``."""
    if value is None:
        return None
    key = _GENDER_STRIP_RE.sub("", str(value).casefold())
    if key in _GENDER_FEMALE_TOKENS:
        return "f"
    if key in _GENDER_MALE_TOKENS:
        return "m"
    return None


def _log(change_log, *, step, rule, action, column=None, rows=0, values=0, note=None):
    change_log.append({
        "step": step,
        "rule": rule,
        "action": action,             # drop | null | flag | fill | cast | rename | skip
        "column": column,
        "rows_affected": int(rows),
        "values_affected": int(values),
        "note": note,
    })


def _capture(dropped_frames, removed_df, reason):
    if removed_df.height:
        dropped_frames.append(
            removed_df.with_columns(pl.lit(reason).alias(_DROP_REASON))
        )


def _mask_count(df, mask_expr):
    return int(df.select(mask_expr.fill_null(False).alias("m")).to_series().sum())


def _apply_row_rule(
    df, mask_expr, *, action, flag_name, reason, step, dropped_frames,
    change_log, column=None, change_frames=None,
):
    """Flag / null / drop the rows selected by ``mask_expr`` and log it."""
    mask = mask_expr.fill_null(False)
    count = _mask_count(df, mask)
    if not count:
        return df

    if action == "drop":
        _capture(dropped_frames, df.filter(mask), reason)
        df = df.filter(~mask)
        _log(change_log, step=step, rule=reason, action="drop",
             column=column, rows=count)
    elif action == "null" and column is not None:
        before = df.select([_ROW_ID, column]) if change_frames is not None else None
        df = df.with_columns(
            pl.when(mask).then(None).otherwise(pl.col(column)).alias(column)
        )
        if change_frames is not None:
            change_frames.extend(
                _diff_cells(before, df.select([_ROW_ID, column]),
                            [column], step, reason)
            )
        _log(change_log, step=step, rule=reason, action="null",
             column=column, values=count)
    else:  # "flag"  (also the fallback when "null" has no single column)
        if flag_name in df.columns:
            df = df.with_columns((pl.col(flag_name) | mask).alias(flag_name))
        else:
            df = df.with_columns(mask.alias(flag_name))
        _log(change_log, step=step, rule=reason, action="flag",
             column=column, rows=count)
    return df


def _looks_numeric(series):
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return False
    return non_null.cast(pl.Float64, strict=False).null_count() == 0


def _junk_upper(options):
    return [t.strip().upper() for t in (options.get("numeric_junk_tokens") or [])]


def _drop_junk(series_non_null, junk_upper):
    """Drop the hard-junk values from an already-non-null String Series."""
    if not junk_upper:
        return series_non_null
    keep = ~series_non_null.str.strip_chars().str.to_uppercase().is_in(junk_upper)
    return series_non_null.filter(keep)


def _numeric_parse_ratio(series, strip_chars, junk_upper):
    """Fraction of non-null, non-junk values that parse as a real number.

    Currency / grouping characters are stripped first, so ``"$1,234.50"`` counts
    as numeric.  Junk tokens (``ERROR``, ``UNKNOWN`` ...) are removed from the
    denominator - they are destined to become null, not evidence of "text".
    """
    non_null = series.drop_nulls().str.strip_chars()
    non_null = _drop_junk(non_null, junk_upper)
    n = non_null.len()
    if n == 0:
        return 0.0
    if strip_chars:
        non_null = non_null.str.replace_all("[" + re.escape(strip_chars) + "]", "")
    parsed_nulls = non_null.cast(pl.Float64, strict=False).null_count()
    return (n - parsed_nulls) / n


def _has_zero_padded_codes(series):
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return False
    return bool(non_null.str.contains(r"^-?0[0-9]").any())


def _resolve_numeric_strategy(series, strategy, skew_threshold=1.0):
    """'auto' -> 'mean' for a near-symmetric column, else 'median'."""
    if strategy != "auto":
        return strategy
    try:
        sk = series.drop_nulls().skew()
    except Exception:
        sk = None
    return "mean" if (sk is not None and abs(sk) < skew_threshold) else "median"


def _fill_value(series, strategy, constant=None):
    if strategy == "constant":
        return constant
    if strategy == "median":
        return series.median()
    if strategy == "mean":
        return series.mean()
    if strategy == "mode":
        modes = series.drop_nulls().mode()
        return modes.sort()[0] if modes.len() else None
    return None  # "skip"


def _looks_identifier(series, name, min_rows, unique_ratio):
    """True when a column behaves like a primary key / reference code.

    Runs in PHASE 2, before any type conversion, so most inputs are still text.
    Conservative by construction:

    * A column whose name matches ``_ID_NAME_RE`` (``id``, ``code``, ``ref``,
      ``key``, ``no``, ``num``, ``uuid``, ...) and that is >= ``unique_ratio``
      distinct is an identifier - digits or not.
    * With no name hint, only a *string* column that is 100% distinct, has no
      embedded whitespace, is short (<= 40 chars), contains at least one letter
      (so pure numbers and dates are excluded) and does not parse as a date is
      treated as an identifier.

    A column named like a date (``_DATE_NAME_RE``) is never an identifier.
    """
    dtype = series.dtype
    if dtype in (pl.Float64, pl.Float32, pl.Boolean, pl.Date, pl.Datetime, pl.Time):
        return False
    if dtype != pl.String and not dtype.is_integer():
        return False
    if _DATE_NAME_RE.search(name):
        return False

    non_null = series.drop_nulls()
    n = non_null.len()
    if n < min_rows:
        return False
    if non_null.n_unique() / n < unique_ratio:
        return False

    if _ID_NAME_RE.search(name):
        return True

    if dtype != pl.String or non_null.n_unique() != n:
        return False
    sample = non_null.head(200)
    if bool(sample.str.contains(r"\s").any()):
        return False
    if (sample.str.len_chars().mean() or 0) > 40:
        return False
    if not bool(sample.str.contains(r"[A-Za-z]").any()):
        return False            # pure numbers / codes-of-digits need a name hint
    if bool(sample.str.contains(_DATELIKE_RE).any()):
        parsed = _parse_datelike(sample, quick=True, min_ratio=0.5)
        if parsed and parsed["n_parsed"] >= 0.5 * sample.len():
            return False        # it is really a date
    return True


def _boolean_profile(series, true_tokens, false_tokens, min_ratio):
    """(is_boolean, n_invalid) for a text column under the given vocab / ratio."""
    non_null = series.drop_nulls().str.strip_chars().str.to_lowercase()
    total = non_null.len()
    if total == 0:
        return False, 0
    vocab = set(true_tokens) | set(false_tokens)
    n_valid = int(non_null.is_in(list(vocab)).sum())
    if n_valid / total < min_ratio:
        return False, 0
    return True, total - n_valid


def _iqr_mad_bounds(series, k, interpolation):
    """Exact fence used by PHASE 4.4.

    ``series`` is the non-null numeric values of one column.

        Q1 = quantile(0.25, interpolation) ; Q3 = quantile(0.75, interpolation)
        IQR = Q3 - Q1
        if IQR > 0:
            lower = Q1 - k*IQR ;  upper = Q3 + k*IQR          (method "IQR")
        else:                    # no spread in the central half of the data
            MAD = median(|x - median(x)|)
            if MAD == 0: return None            (no dispersion -> no outliers)
            lower = median - k*1.4826*MAD ; upper = median + k*1.4826*MAD  ("MAD")

    A value v is an outlier  <=>  v < lower  OR  v > upper.

    Returns ``(lower, upper, method)`` or ``None``.
    """
    q1 = series.quantile(0.25, interpolation=interpolation)
    q3 = series.quantile(0.75, interpolation=interpolation)
    if q1 is None or q3 is None:
        return None
    iqr = q3 - q1
    if iqr > 0:
        return q1 - k * iqr, q3 + k * iqr, "IQR"
    med = series.median()
    mad = (series - med).abs().median()
    if not mad or mad <= 0:
        return None
    scaled = 1.4826 * mad
    return med - k * scaled, med + k * scaled, "MAD"


def _parse_datelike(series, report_ratio=0.5, quick=False, min_ratio=0.6):
    """Pick the date interpretation that parses the most values.

    Returns a dict:
        parsed          - the parsed Series (Date or Datetime)
        n_parsed        - non-null count after parsing
        format          - human label of the winning interpretation
        rivals          - [{"format", "n_parsed", "differs"}] for every other
                          interpretation that parsed >= report_ratio * n_parsed
                          values; ``differs`` is the number of rows where it
                          disagrees with the winner
        ambiguous       - True when any rival disagrees on >= 1 row
    or ``None`` when nothing parsed.

    ``quick=True`` (used during profiling) stops at the first format that clears
    ``min_ratio`` of the non-null values and skips rival / ambiguity analysis -
    an order-of-magnitude faster on wide data.  The full ambiguity analysis then
    runs once, in phase 3.5, only on the handful of confirmed date columns.
    """
    n_total = series.len()
    candidates = []

    def _try(label, fn):
        try:
            parsed = fn()
        except Exception:
            return None
        if parsed.dtype not in (pl.Date, pl.Datetime):
            return None
        got = parsed.drop_nulls().len()
        if got:
            candidates.append((label, parsed, got))
        return got

    _casters = [
        ("ISO (inferred)", lambda: series.str.to_date(strict=False)),
        ("ISO datetime (inferred)", lambda: series.str.to_datetime(strict=False)),
    ]
    for fmt in _DATE_FORMATS:
        _casters.append((fmt, lambda f=fmt: series.str.to_date(f, strict=False)))
        _casters.append(
            (fmt + " %H:%M:%S", lambda f=fmt: series.str.to_datetime(f, strict=False))
        )

    for label, fn in _casters:
        got = _try(label, fn)
        if quick and got and n_total and got >= min_ratio * n_total:
            return {
                "parsed": candidates[-1][1], "n_parsed": got,
                "format": label, "rivals": [], "ambiguous": False,
            }

    candidates = [c for c in candidates if c[2] > 0]
    if not candidates:
        return None

    candidates.sort(key=lambda c: c[2], reverse=True)
    win_label, win_parsed, win_n = candidates[0]

    rivals = []
    win_date = win_parsed.cast(pl.Date, strict=False)
    for label, parsed, n in candidates[1:]:
        if n < report_ratio * win_n:
            continue
        differs = int(
            (parsed.cast(pl.Date, strict=False) != win_date)
            .fill_null(False).sum()
        )
        rivals.append({"format": label, "n_parsed": n, "differs": differs})

    # Only an *equally complete* rival (parses as many rows as the winner) that
    # disagrees on a row makes the parse genuinely ambiguous.  A rival that
    # fails on some rows the winner handled is simply the weaker reading (this
    # is how a value like "13/06/2021" disambiguates DD/MM from MM/DD).
    ambiguous = any(
        r["n_parsed"] >= win_n and r["differs"] > 0 for r in rivals
    )

    return {
        "parsed": win_parsed,
        "n_parsed": win_n,
        "format": win_label,
        "rivals": rivals,
        "ambiguous": ambiguous,
    }


_DMY_SEP_RE = re.compile(r"[/.\-]")


def _numeric_dmy_separator(series):
    """The separator of a swap-prone ``d[d]<sep>m[m]<sep>yyyy`` numeric column.

    Returns ``"-"`` / ``"/"`` / ``"."`` when *every* sampled value is two 1-2
    digit fields and a 4-digit year, so day and month could be exchanged; else
    ``None`` (ISO ``yyyy-mm-dd``, spelled months, ``yyyymmdd`` are all excluded).
    """
    sample = series.drop_nulls().str.strip_chars().head(500)
    if sample.len() == 0 or bool(sample.str.contains(r"[A-Za-z]").any()):
        return None
    for sep in ("-", "/", "."):
        pat = r"^\d{1,2}\%s\d{1,2}\%s\d{4}$" % (sep, sep)
        if bool(sample.str.contains(pat).all()):
            return sep
    return None


def _repair_dm_swaps(series, result):
    """Re-parse the rows the dominant field order missed, with day/month swapped.

    A value like ``"05-25-2026"`` in an otherwise ``DD-MM-YYYY`` column fails
    that reading (there is no month 25) but parses fine as ``MM-DD-YYYY``.  The
    dominant order is read straight from the data (whichever of the two parses
    more rows), so this works even when the winning parser was Polars' format
    inference.  Only rows the winner left ``null`` are touched - it can recover
    data, never rewrite an already-parsed date.

    Returns ``(parsed_series, n_repaired)`` - replaces ``result["parsed"]``.
    """
    won = result["parsed"]
    if won.dtype not in (pl.Date, pl.Datetime):
        return won, 0
    sep = _numeric_dmy_separator(series)
    if sep is None:
        return won, 0

    dmy = series.str.to_date(f"%d{sep}%m{sep}%Y", strict=False)
    mdy = series.str.to_date(f"%m{sep}%d{sep}%Y", strict=False)
    n_dmy, n_mdy = dmy.drop_nulls().len(), mdy.drop_nulls().len()
    if n_dmy == n_mdy:
        return won, 0                      # no dominant order -> can't decide
    minor = mdy if n_dmy > n_mdy else dmy
    if minor.dtype != won.dtype:
        minor = minor.cast(won.dtype, strict=False)

    tmp = pl.DataFrame({"won": won, "minor": minor, "src": series})
    repair = (
        pl.col("won").is_null()
        & pl.col("src").is_not_null()
        & pl.col("minor").is_not_null()
    )
    n = int(tmp.select(repair.alias("m")).to_series().sum())
    if not n:
        return won, 0
    merged = tmp.select(
        pl.when(repair).then(pl.col("minor")).otherwise(pl.col("won")).alias("v")
    ).to_series()
    return merged, n


def _diff_cells(before, after, columns, step, reason):
    """Long-format frame of the cells that changed between two DataFrames.

    Both frames must carry ``_ROW_ID``.  null->null counts as unchanged;
    value->null, null->value and value->value(different) are all recorded.
    """
    frames = []
    ids = before.get_column(_ROW_ID)
    for column in columns:
        if column not in before.columns or column not in after.columns:
            continue
        # Compare as text so a dtype change (str -> Int8 / Date / ...) is still
        # diffable; null->null counts as unchanged.
        old = before.get_column(column).cast(pl.String)
        new = after.get_column(column).cast(pl.String)
        changed = (
            (old != new).fill_null(True) & ~(old.is_null() & new.is_null())
        )
        idx = changed.arg_true()
        if idx.len() == 0:
            continue
        frames.append(pl.DataFrame({
            "row_id": ids.gather(idx),
            "column": pl.Series([column] * idx.len(), dtype=pl.String),
            "step": pl.Series([step] * idx.len(), dtype=pl.String),
            "old_value": old.gather(idx),
            "new_value": new.gather(idx),
            "reason": pl.Series([reason] * idx.len(), dtype=pl.String),
        }))
    return frames


def _near_duplicate_flags(df, columns, max_differing, max_combos):
    """Boolean Series: True where the row equals another on all but <= D columns.

    Precise definition (D = ``max_differing``, comparison columns = ``columns``):
    a row R is a near-duplicate iff there is a DIFFERENT row R' and a set S of at
    most D columns such that R and R' are equal on every column in
    ``columns \\ S`` (nulls compared equal).  Exact duplicates are assumed to
    have been removed already, so for D = 1 "equal on all but one column"
    implies the remaining column genuinely differs.

    Returns ``(mask, combos_tried)`` or ``(None, reason)`` when skipped.
    """
    if len(columns) < 2:
        return None, "fewer than 2 comparison columns"

    total_combos = sum(
        len(list(itertools.combinations(range(len(columns)), d)))
        for d in range(1, max_differing + 1)
    )
    if total_combos > max_combos:
        return None, (
            f"{total_combos} held-out column combinations exceeds "
            f"near_duplicate_max_combos={max_combos}"
        )

    mask = None
    tried = 0
    for d in range(1, max_differing + 1):
        for held_out in itertools.combinations(columns, d):
            keys = [c for c in columns if c not in held_out]
            if not keys:
                continue
            dup = df.select(keys).is_duplicated()
            mask = dup if mask is None else (mask | dup)
            tried += 1
    return mask, tried


# --------------------------------------------------------------------------- #
# Column-role profiling  (PHASE 1.5) - the heart of the dataset-agnostic engine
# --------------------------------------------------------------------------- #
# Regex strings passed straight to Polars' ``str.contains`` (Rust regex engine,
# which accepts a leading ``(?i)`` inline flag).  Kept as strings, not
# ``re.compile`` objects, because Python's ``.pattern`` would drop the flag.
_MONTH_TOKEN_RE = r"(?i)^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?$"
# A value that "looks like a date": digits split by / - . or a spelled month.
_DATELIKE_RE = (
    r"(?i)\d[/.\-]\d|\d{4}[/.\-]\d{2}|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b"
)


def _all_month_names(series, min_ratio=0.9):
    non_null = series.drop_nulls().str.strip_chars()
    n = non_null.len()
    if n == 0:
        return False
    hits = int(non_null.str.contains(_MONTH_TOKEN_RE).sum())
    return hits / n >= min_ratio


def _content_is_datelike(series, name, min_parse_ratio, junk_upper=()):
    """Return the _parse_datelike result only if the column really is dates.

    Guards against years / ids / plain numbers:

    * MOST raw strings (>= 50%) must contain a date separator or a spelled-out
      month - unless the column is *named* like a date (``_DATE_NAME_RE``), in
      which case that gate is relaxed; OR every value is 8-digit ``YYYYMMDD``;
    * ``_parse_datelike`` must then cover >= ``min_parse_ratio`` of the non-null,
      non-junk values (``ERROR``/``UNKNOWN`` are destined for null, so they do
      not count as "not a date"); and
    * the resulting years must land in 1900..2100.
    """
    non_null = series.drop_nulls().str.strip_chars()
    non_null = _drop_junk(non_null, list(junk_upper))
    n = non_null.len()
    if n == 0:
        return None
    sample = non_null.head(1000)
    datelike_frac = float(sample.str.contains(_DATELIKE_RE).fill_null(False).mean() or 0)
    all_yyyymmdd = bool(sample.str.contains(r"^\d{8}$").all())
    name_hint = bool(_DATE_NAME_RE.search(name))
    if not (datelike_frac >= 0.5 or all_yyyymmdd or name_hint):
        return None
    # quick=True: stop at the first format clearing the bar, no rival analysis
    parsed = _parse_datelike(non_null, quick=True, min_ratio=min_parse_ratio)
    if parsed is None or parsed["n_parsed"] < min_parse_ratio * n:
        return None
    years = parsed["parsed"].cast(pl.Date, strict=False).dt.year().drop_nulls()
    if years.len() and (years.min() < 1900 or years.max() > 2100):
        return None
    return parsed


def _infer_one_role(series, name, options):
    """Infer a single column's role from its contents (name is a weak hint)."""
    dtype = series.dtype
    non_null = series.drop_nulls()
    n = non_null.len()

    if n == 0:
        return "empty", "all values missing"
    distinct = non_null.n_unique()
    if distinct <= 1:
        return "constant", f"single value {non_null.head(1).to_list()}"

    if dtype == pl.Boolean:
        return "boolean", "Boolean dtype"
    if dtype in (pl.Date, pl.Datetime, pl.Time):
        return "datetime", f"{dtype} dtype"
    if dtype.is_numeric():
        if set(non_null.unique().to_list()) <= {0, 1}:
            return "boolean", "numeric column with only 0/1"
        thresh = max(options["outlier_min_unique"], int(0.02 * n))
        kind = "discrete" if distinct <= thresh else "continuous"
        return "numeric", f"{dtype} ({kind}, {distinct} distinct)"

    # ---- string columns ------------------------------------------------- #
    name_id = bool(_ID_NAME_RE.search(name))
    unique_ratio = distinct / n
    if (name_id and unique_ratio >= options["id_unique_ratio"]
            and n >= options["id_min_rows"]):
        return "identifier", f"id-like name + {unique_ratio:.0%} distinct"

    junk_upper = _junk_upper(options)

    if _all_month_names(series):
        return "month_name", "values are month names"

    if _content_is_datelike(
        series, name, options["date_min_parse_ratio"], junk_upper
    ) is not None:
        return "datetime", "values parse as dates (junk tokens ignored)"

    is_bool, _ = _boolean_profile(
        series,
        [t.lower() for t in options["boolean_true_tokens"]],
        [t.lower() for t in options["boolean_false_tokens"]],
        options["boolean_min_ratio"],
    )
    if is_bool:
        return "boolean", "values are true/false tokens"

    numeric_now = _looks_numeric(series) and not _has_zero_padded_codes(series)
    numeric_after_repair = False
    if not numeric_now and options.get("clean_numeric_text", True):
        strip = options.get("numeric_strip_chars", "") or ""
        if strip:
            stripped = non_null.head(1000).str.replace_all(
                "[" + re.escape(strip) + "]", ""
            )
            numeric_after_repair = (
                bool((stripped != non_null.head(1000)).any())
                and stripped.cast(pl.Float64, strict=False).null_count() == 0
            )
    if numeric_now or numeric_after_repair:
        thresh = max(options["outlier_min_unique"], int(0.02 * n))
        kind = "discrete" if distinct <= thresh else "continuous"
        tag = "numeric text" + ("" if numeric_now else " after currency/grouping strip")
        return "numeric", f"{tag} ({kind})"

    # Tolerant numeric: mostly numbers, the rest is junk (ERROR/UNKNOWN) or a
    # few typos.  Not applied to identifier-named or zero-padded columns.
    if not name_id and not _has_zero_padded_codes(series):
        ratio = _numeric_parse_ratio(
            series, options.get("numeric_strip_chars", "") or "", junk_upper
        )
        if ratio >= options.get("numeric_min_parse_ratio", 0.6):
            thresh = max(options["outlier_min_unique"], int(0.02 * n))
            non_junk = _drop_junk(non_null.str.strip_chars(), junk_upper)
            kind = "discrete" if non_junk.n_unique() <= thresh else "continuous"
            return "numeric", (
                f"{ratio:.0%} of non-junk values parse as numbers ({kind})"
            )

    if _looks_identifier(series, name, options["id_min_rows"],
                         options["id_unique_ratio"]):
        return "identifier", "unique, code-shaped values"

    avg_len = non_null.head(1000).str.len_chars().mean() or 0.0
    if (distinct <= options["categorical_max_distinct"]
            and unique_ratio <= options["categorical_max_distinct_frac"]
            and avg_len <= options["text_min_avg_len"]):
        return "categorical", f"{distinct} distinct, avg len {avg_len:.0f}"

    return "text", f"{distinct} distinct, avg len {avg_len:.0f}"


def infer_column_roles(df, options):
    """{column: {"role", "evidence", "dtype", "distinct", "null_frac", "sample"}}.

    Content-driven.  ``options['column_roles']`` pins any column explicitly.
    Used by PHASE 1.5 and by the standalone profiler in ``profile.py``.
    """
    pinned = options.get("column_roles") or {}
    out = {}
    n_rows = df.height or 1
    # Roles are STRUCTURAL - a representative sample settles them and keeps
    # profiling ~O(1) on huge inputs.  Full-frame stats (null_frac, distinct)
    # are still computed exactly on the column below.
    sample_n = int(options.get("profile_sample_rows", 0) or 0)
    sample = (
        df.head(sample_n) if 0 < sample_n < df.height else df
    )
    for column in df.columns:
        if column in (_ROW_ID, _DROP_REASON) or column.startswith("flag_"):
            continue
        series = df[column]
        if column in pinned:
            role, evidence = pinned[column], "pinned via column_roles"
        elif not options.get("role_inference", True):
            role, evidence = "unknown", "role inference disabled"
        else:
            role, evidence = _infer_one_role(sample[column], column, options)
        out[column] = {
            "role": role,
            "evidence": evidence,
            "dtype": str(series.dtype),
            "distinct": int(series.drop_nulls().n_unique()),
            "null_frac": round(series.null_count() / n_rows, 4),
            "sample": [str(v) for v in series.drop_nulls().head(3).to_list()],
        }
    return out


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #
_EASTERN_DIGITS_FROM = list("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹") + ["٫", "٬"]
_EASTERN_DIGITS_TO = list("01234567890123456789") + [".", ","]


def clean_dataset(df: pl.DataFrame, options=None):
    options = _resolve_options(options)

    original_rows = df.height
    change_log = []
    transformations = []
    dropped_frames = []
    change_frames = [] if options["record_cell_changes"] else None

    # ================================================================= #
    # PHASE 1 - STRUCTURE  (no cell value is touched here)
    # ================================================================= #
    # 1.1 Standardize column names --------------------------------------- #
    if options["standardize_columns"]:
        new_columns, used = {}, set()
        for column in df.columns:
            base = new_name = _standardize_name(column)
            n = 0
            while new_name in used:     # "a", "A", "a_1" -> a, a_1, a_1_1
                n += 1
                new_name = f"{base}_{n}"
            used.add(new_name)
            new_columns[column] = new_name
        if any(old != new for old, new in new_columns.items()):
            renamed = sum(1 for o, n in new_columns.items() if o != n)
            df = df.rename(new_columns)
            transformations.append("Standardized column names")
            _log(change_log, step="columns",
                 rule="column name -> snake_case", action="rename",
                 values=renamed)

    schema_before = {c: str(dtype) for c, dtype in df.schema.items()}
    # captured after column-name standardisation so keys match the output
    missing_before = {c: int(df[c].null_count()) for c in df.columns}

    # 1.2 Add an origin id so every change stays traceable -------------- #
    #     _ROW_ID is always the 0-based origin index (the reliable join key
    #     used internally for cell diffing).  When row_id_style == "uuid" a
    #     stable {origin index -> uuid4} map is built here and applied to the
    #     cleaned frame, the audit frame and the change log at the very end, so
    #     the same origin row carries the same uuid everywhere.
    if _ROW_ID in df.columns:
        df = df.drop(_ROW_ID)
    df = df.with_row_index(_ROW_ID)
    row_uuid_map = None      # DataFrame {_ROW_ID: Int64, "row_id": String}
    if options["keep_row_id"] and options["row_id_style"] == "uuid":
        _uids = _uuid4_batch(df.height)
        row_uuid_map = pl.DataFrame(
            {_ROW_ID: range(len(_uids)), "row_id": _uids},
            schema={_ROW_ID: pl.Int64, "row_id": pl.String},
        )

    # 1.3 / 1.4 Structural column cleanup + diagnostics --------------- #
    columns_dropped = []
    column_diagnostics = []

    if options["drop_empty_columns"] and df.height:
        empty = [c for c in _data_columns(df) if df[c].null_count() == df.height]
        if empty:
            df = df.drop(empty)
            columns_dropped += [
                {"column": c, "reason": "column is entirely empty"} for c in empty
            ]
            _log(change_log, step="columns",
                 rule="dropped entirely-empty column(s)", action="drop",
                 note=str(empty))

    const_cols = [
        c for c in _data_columns(df)
        if df[c].drop_nulls().len() and df[c].drop_nulls().n_unique() <= 1
    ]
    for c in const_cols:
        column_diagnostics.append({
            "column": c, "issue": "constant",
            "detail": f"single value {df[c].drop_nulls().head(1).to_list()}",
        })
    if options["drop_constant_columns"] and const_cols:
        df = df.drop(const_cols)
        columns_dropped += [
            {"column": c, "reason": "single constant value"} for c in const_cols
        ]
        _log(change_log, step="columns",
             rule="dropped constant column(s)", action="drop", note=str(const_cols))

    if df.height:
        for c in _data_columns(df):
            ratio = df[c].null_count() / df.height
            if ratio >= options["high_null_ratio"]:
                column_diagnostics.append({
                    "column": c, "issue": "high_null", "detail": f"{ratio:.1%} missing",
                })

    if options["report_duplicate_columns"]:
        seen = {}
        for c in _data_columns(df):
            sig = (str(df[c].dtype), df[c].null_count(),
                   tuple(df[c].drop_nulls().head(64).to_list()))
            if sig in seen:
                column_diagnostics.append({
                    "column": c, "issue": "duplicate_of",
                    "detail": f"appears identical to '{seen[sig]}'",
                })
            else:
                seen[sig] = c

    # ================================================================= #
    # PHASE 2 - CLEANING
    # ================================================================= #
    # 2.1 Normalize text: unicode form -> collapse inner whitespace -> trim -
    string_columns = _string_columns(df)
    if string_columns and (
        options["trim_whitespace"] or options["collapse_whitespace"]
        or options["unicode_normalize"]
    ):
        before = df.select([_ROW_ID, *string_columns])
        exprs = []
        for c in string_columns:
            e = pl.col(c)
            if options["unicode_normalize"]:
                e = e.str.normalize(options["unicode_normalize"])
                # Arabic-Indic / Persian digits (and the Arabic decimal +
                # thousands marks) -> ASCII, so "٢٥" parses as 25 instead of
                # failing the numeric cast and losing the whole row.
                e = e.str.replace_many(_EASTERN_DIGITS_FROM, _EASTERN_DIGITS_TO)
            if options["collapse_whitespace"]:
                e = e.str.replace_all(r"\s+", " ")
            if options["trim_whitespace"]:
                e = e.str.strip_chars()
            exprs.append(e.alias(c))
        df = df.with_columns(exprs)
        changed = sum(
            int((before[c] != df[c]).fill_null(False).sum()) for c in string_columns
        )
        if changed:
            transformations.append("Normalized text (unicode form + whitespace)")
            _log(change_log, step="text_normalize",
                 rule="unicode normalize + collapse internal whitespace + trim ends",
                 action="fill", values=changed)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, *string_columns]), string_columns,
                    "text_normalize", "unicode / whitespace normalization"))

    # 2.2 Disguised missing text -> real null (one rule, every text column) -
    tokens = list(options["null_tokens"] or [])
    string_columns = _string_columns(df)
    if (options["empty_to_null"] or tokens) and string_columns:
        before = (
            df.select([_ROW_ID, *string_columns])
            if change_frames is not None else None
        )
        nulls_before = sum(df[c].null_count() for c in string_columns)
        for column in string_columns:
            predicate = pl.col(column).is_in(tokens)
            if options["empty_to_null"]:
                predicate = predicate | (
                    pl.col(column).str.len_chars() == 0
                ) | pl.col(column).str.contains(r"^[\s\W_]+$")
            df = df.with_columns(
                pl.when(predicate).then(None).otherwise(pl.col(column)).alias(column)
            )
        normalized = sum(df[c].null_count() for c in string_columns) - nulls_before
        if normalized:
            transformations.append(
                "Converted blanks and placeholder text (NULL, N/A, -, ...) to missing"
            )
            _log(change_log, step="missing_values",
                 rule=f"text in {sorted(set(tokens) | {'<empty>'})[:8]}..., or "
                      "purely punctuation/whitespace -> missing",
                 action="null", values=int(normalized))
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, *string_columns]), string_columns,
                    "missing_values", "disguised-missing token -> null"))

    # 2.2b Learned rules - BEFORE profiling, so "12 kg" profiles as a number. --
    learned_applied, learned_failures = [], []
    untouchable = (
        set(options["id_columns"] or []) | set(options["downcast_exclude"])
        | {c for c, r in (options["column_roles"] or {}).items()
           if r in ("identifier", "ignore")}
    )
    if options["learned_rules"]:
        from app.etl.rules import apply_rules

        text_cols = _string_columns(df)
        before = df.select([_ROW_ID, *text_cols])
        df, learned_applied, learned_failures = apply_rules(
            df, options["learned_rules"], protected=untouchable,
            junk_upper=_junk_upper(options),
            strip_chars=options["numeric_strip_chars"] or "",
            only_columns=text_cols,
        )
        for hit in learned_applied:
            unit = f" (unit {hit['unit_removed']!r})" if hit["unit_removed"] else ""
            _log(change_log, step="learned_rules",
                 rule=f"{hit['column']}: learned rule #{hit['rule_id']} "
                      f"v{hit['version']} {hit['kind']}{unit}",
                 action="fill", column=hit["column"], values=hit["cells"])
        if learned_applied:
            touched = sorted({h["column"] for h in learned_applied})
            transformations.append(f"Applied learned rules: {touched}")
            if change_frames is not None:
                for c in touched:
                    ids = ", ".join(f"#{h['rule_id']} v{h['version']}"
                                    for h in learned_applied if h["column"] == c)
                    change_frames.extend(_diff_cells(
                        before, df, [c], "learned_rules", f"learned rule {ids}"))

    # 2.3 PROFILE - infer a role for every column from its (now clean) contents.
    column_roles = infer_column_roles(df, options)
    roles_by_name = {c: info["role"] for c, info in column_roles.items()}
    if column_roles:
        _log(change_log, step="profile",
             rule="inferred column roles from data content",
             action="skip",
             note=str({c: r for c, r in roles_by_name.items()}))

    def _role_is(role):
        return [c for c, r in roles_by_name.items() if r == role]

    # 2.4 Lock identifier columns - BEFORE any type change or imputation.
    #     A locked column is never converted, imputed or outlier-flagged.
    id_like = set(options["id_columns"] or []) | set(_role_is("identifier"))
    id_like &= set(df.columns)
    # Columns the caller asked us to leave completely alone.
    ignore_cols = set(_role_is("ignore"))
    if id_like:
        _log(change_log, step="identifiers",
             rule="identifier column(s) locked - not converted, imputed or "
                  "outlier-flagged",
             action="skip", note=str(sorted(id_like)))

    protected = id_like | ignore_cols | set(options["downcast_exclude"])
    numeric_role_cols = [
        c for c in _role_is("numeric") if c not in protected
    ]
    date_role_cols = [
        c for c in _role_is("datetime") if c not in protected
    ]

    unknown_issues = []
    if options["detect_unknown_issues"]:
        from app.etl.rules import detect_issues

        try:
            unknown_issues = detect_issues(
                df, roles_by_name, protected=protected | untouchable,
                junk_upper=_junk_upper(options),
                strip_chars=options["numeric_strip_chars"] or "",
            )
        except Exception as exc:  # noqa: BLE001 - advisory, must not break a run
            _log(change_log, step="learned_rules",
                 rule=f"issue detection skipped ({exc})", action="skip")

    # 2.5 Junk tokens inside NUMERIC / DATETIME columns -> null ---------- #
    #     (case-insensitive; e.g. ERROR / UNKNOWN / #DIV/0! in `quantity`).
    #     Runs BEFORE type coercion and BEFORE imputation so no junk string
    #     ever survives inside a numeric or date column.  Text / categorical
    #     columns are untouched here - "Unknown" there follows the placeholder
    #     policy in phase 4.2.
    junk_upper = _junk_upper(options)
    junk_nulled = {}
    if junk_upper:
        for column in numeric_role_cols + date_role_cols:
            if df[column].dtype != pl.String:
                continue
            mask = pl.col(column).str.strip_chars().str.to_uppercase().is_in(junk_upper)
            count = _mask_count(df, mask)
            if not count:
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                pl.when(mask).then(None).otherwise(pl.col(column)).alias(column)
            )
            junk_nulled[column] = count
            _log(change_log, step="missing_values",
                 rule=f"{column}: junk token (ERROR / UNKNOWN / ...) in a "
                      f"{roles_by_name.get(column)} column -> missing",
                 action="null", column=column, values=count)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "missing_values", "junk token in numeric/date column -> null"))
        if junk_nulled:
            transformations.append(
                f"Nulled junk tokens in numeric/date columns: {junk_nulled}"
            )

    # ================================================================= #
    # PHASE 3 - TRANSFORMATION   (id_like / ignored columns skipped throughout)
    # ================================================================= #

    # 3.1 Repair numeric text: strip currency / grouping symbols ----------
    numeric_text_cleaned = []
    if options["clean_numeric_text"]:
        strip_chars = options["numeric_strip_chars"]
        char_class = "[" + re.escape(strip_chars) + "]"
        for column in _string_columns(df):
            if column in protected:
                continue
            non_null = df[column].drop_nulls()
            if non_null.len() == 0:
                continue
            stripped = non_null.str.replace_all(char_class, "")
            if not bool((stripped != non_null).any()):
                continue
            # For a numeric-role column, strip even if a few values still will
            # not parse (they become null in 3.2).  Otherwise require a clean
            # 100% parse so we do not mangle a text column.
            if (column not in numeric_role_cols
                    and stripped.cast(pl.Float64, strict=False).null_count() != 0):
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                pl.col(column).str.replace_all(char_class, "").alias(column)
            )
            numeric_text_cleaned.append(column)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "numeric_text", f"stripped {strip_chars!r} for numeric parse"))
        if numeric_text_cleaned:
            transformations.append(
                f"Repaired numeric text columns: {numeric_text_cleaned}"
            )
            _log(change_log, step="types",
                 rule=f"removed {strip_chars!r} from numeric-looking text",
                 action="cast", note=str(numeric_text_cleaned))

    # 3.2 Convert numeric text columns to real Int64 / Float64 ---------- #
    #     A column qualifies if EVERY non-null value parses (strict) OR the
    #     profiler tagged it "numeric" and ``coerce_numeric`` is on - in which
    #     case any remaining non-numeric value becomes null and is logged.
    columns_downcast = []
    numeric_coerced = {}
    if options["downcast_numeric_strings"]:
        for column in _string_columns(df):
            if column in protected or _has_zero_padded_codes(df[column]):
                continue
            series = df[column]
            strict_ok = _looks_numeric(series)
            coerce_ok = (
                column in numeric_role_cols and options.get("coerce_numeric", True)
            )
            if not (strict_ok or coerce_ok):
                continue

            as_float = series.cast(pl.Float64, strict=False)
            n_lost = series.drop_nulls().len() - as_float.drop_nulls().len()
            non_null = as_float.drop_nulls()
            is_integer = (
                non_null.len() > 0
                and (non_null == non_null.round(0)).all()
                and not series.drop_nulls().str.contains(r"[.eE]").any()
            )
            before = (
                df.select([_ROW_ID, column])
                if (change_frames is not None and n_lost) else None
            )
            df = df.with_columns(
                (as_float.cast(pl.Int64) if is_integer else as_float).alias(column)
            )
            columns_downcast.append(column)
            if n_lost:
                numeric_coerced[column] = int(n_lost)
                _log(change_log, step="missing_values",
                     rule=f"{column}: {n_lost} non-numeric value(s) could not be "
                          "parsed -> missing (numeric coercion)",
                     action="null", column=column, values=int(n_lost))
                if before is not None:
                    change_frames.extend(_diff_cells(
                        before, df.select([_ROW_ID, column]), [column],
                        "missing_values", "unparseable value in numeric column -> null"))
        if columns_downcast:
            transformations.append(f"Converted numeric text columns: {columns_downcast}")
            _log(change_log, step="types",
                 rule="numeric text parsed to Int64 / Float64",
                 action="cast", note=str(columns_downcast))

    # 3.3 Normalize yes/no/true/false text -----------------------------
    #     A column is converted only when >= boolean_min_ratio of its non-null
    #     values are recognized tokens (default 1.0 => any stray value leaves
    #     the column as text).  Below 1.0, stray values follow
    #     boolean_invalid_action ("null" => set to missing, "skip" => leave
    #     the whole column as text).
    boolean_columns = []
    if options["normalize_booleans"]:
        tset = [t.lower() for t in options["boolean_true_tokens"]]
        fset = [t.lower() for t in options["boolean_false_tokens"]]
        for column in _string_columns(df):
            if column in protected:
                continue
            is_bool, n_invalid = _boolean_profile(
                df[column], tset, fset, options["boolean_min_ratio"]
            )
            if not is_bool:
                continue
            if n_invalid and options["boolean_invalid_action"] == "skip":
                _log(change_log, step="types",
                     rule=f"{column}: left as text ({n_invalid} value(s) are not a "
                          "recognized true/false token)",
                     action="skip", column=column)
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            low = pl.col(column).str.strip_chars().str.to_lowercase()
            as_bool = (
                pl.when(low.is_in(tset)).then(True)
                .when(low.is_in(fset)).then(False)
                .otherwise(None)
            )
            df = df.with_columns(
                (as_bool.cast(pl.Int8) if options["boolean_as"] == "int" else as_bool)
                .alias(column)
            )
            boolean_columns.append(column)
            if n_invalid:
                _log(change_log, step="types",
                     rule=f"{column}: {n_invalid} unrecognized boolean value(s) -> "
                          "missing",
                     action="null", column=column, values=n_invalid)
            _log(change_log, step="types",
                 rule=f"{column}: true/false text -> {options['boolean_as']} "
                      f"(true={tset}, false={fset})",
                 action="cast", column=column)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "types", "boolean normalization"))
        if boolean_columns:
            transformations.append(f"Normalized boolean columns: {boolean_columns}")

    # 3.4 Month names -> month numbers (1-12) ------------------------
    #     None  => every column the profiler tagged "month_name"
    #     []    => disabled
    #     [...] => exactly these columns
    if options["month_name_columns"] is None:
        month_cols = _role_is("month_name")
    else:
        month_cols = list(options["month_name_columns"])
    for column in month_cols:
        if column not in df.columns or df[column].dtype != pl.String:
            continue
        if column in protected:
            continue
        before = (
            df.select([_ROW_ID, column]) if change_frames is not None else None
        )
        df = df.with_columns(
            pl.col(column).str.strip_chars().str.to_lowercase()
            .replace_strict(MONTH_NAME_TO_NUMBER, default=None, return_dtype=pl.Int8)
            .alias(column)
        )
        _log(change_log, step="types",
             rule=f"{column}: month name -> number (1-12)", action="cast",
             column=column)
        if change_frames is not None:
            change_frames.extend(_diff_cells(
                before, df.select([_ROW_ID, column]), [column],
                "types", "month name -> number"))

    # 3.5 Parse date-like text -> real Date / Datetime -----------------
    #     None  => every column the profiler tagged "datetime" (content-based:
    #              needs a date separator or a spelled month, a sane year range
    #              and a high parse rate - a bare "2016" is NOT a date)
    #     []    => disabled
    #     [...] => exactly these columns
    #     The interpretation that parses the most values wins.  Values that do
    #     not match it become missing (logged).  If a rival format also matches
    #     a large share of rows and DISAGREES on any of them, the parse is
    #     marked ambiguous in the change log and in report["date_parsing"].
    date_columns_parsed = []
    date_parsing = []
    date_swaps_repaired = {}
    date_ambiguous_rows = {}
    if options["parse_dates"]:
        requested = options["date_columns"]
        if requested is None:
            candidates = [
                c for c in _role_is("datetime")
                if c in df.columns and df[c].dtype == pl.String
            ]
        else:
            candidates = [c for c in requested
                          if c in df.columns and df[c].dtype == pl.String]
        for column in candidates:
            if column in protected:
                continue
            series = df[column]
            n = series.drop_nulls().len()
            if n == 0:
                continue
            result = _parse_datelike(series, options["date_ambiguity_report_ratio"])
            if result is None:
                _log(change_log, step="types",
                     rule=f"{column}: left as text (no date format matched)",
                     action="skip", column=column)
                continue

            # Recover rows whose day and month are swapped relative to the
            # column's winning format (e.g. "05-25-2026" in a "%d-%m-%Y" column).
            # Done BEFORE the parse-ratio gate so a column that is only "mostly"
            # parseable because of swapped rows is still adopted.
            swapped_count = 0
            if options["date_dm_swap_repair"]:
                repaired, swapped_count = _repair_dm_swaps(series, result)
                if swapped_count:
                    won_fmt = result["format"]
                    result = dict(result)
                    result["parsed"] = repaired
                    result["n_parsed"] = int(repaired.drop_nulls().len())
                    date_swaps_repaired[column] = swapped_count
                    _log(change_log, step="types",
                         rule=(f"{column}: {swapped_count} row(s) had day/month "
                               f"swapped vs the column's {won_fmt} format - "
                               f"re-parsed with the two fields exchanged"),
                         action="cast", column=column, values=swapped_count)

            if result["n_parsed"] < options["date_min_parse_ratio"] * n:
                _log(change_log, step="types",
                     rule=f"{column}: left as text (only {result['n_parsed']}/{n} "
                          f"parsed; best guess {result['format']})",
                     action="skip", column=column)
                continue

            parsed = result["parsed"]
            if parsed.dtype == pl.Datetime:
                try:
                    if ((parsed.dt.hour().fill_null(0) == 0).all()
                            and (parsed.dt.minute().fill_null(0) == 0).all()
                            and (parsed.dt.second().fill_null(0) == 0).all()):
                        parsed = parsed.dt.date()
                except Exception:
                    pass
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(parsed.alias(column))
            date_columns_parsed.append(column)

            # Rows where day AND month are both <= 12: the DD/MM vs MM/DD
            # reading is genuinely ambiguous for that row - flag for review.
            if (options["flag_ambiguous_dm_dates"]
                    and _numeric_dmy_separator(series) is not None):
                d = pl.col(column).dt.day()
                m = pl.col(column).dt.month()
                amb_mask = (d <= 12) & (m <= 12) & (d != m)
                amb_count = _mask_count(df, amb_mask)
                if amb_count:
                    df = _apply_row_rule(
                        df, amb_mask, action="flag",
                        flag_name=f"flag_date_ambiguous_{column}",
                        reason=(f"{column}: day and month both <= 12 - the "
                                f"DD/MM vs MM/DD reading is ambiguous for "
                                f"this row"),
                        step="types", dropped_frames=dropped_frames,
                        change_log=change_log, column=column,
                    )
                    date_ambiguous_rows[column] = amb_count

            unparsed = n - result["n_parsed"]
            date_parsing.append({
                "column": column,
                "format": result["format"],
                "parsed": result["n_parsed"],
                "unparsed": int(unparsed),
                "dm_swaps_repaired": int(swapped_count),
                "ambiguous": result["ambiguous"],
                "rival_formats": result["rivals"],
            })
            if unparsed:
                _log(change_log, step="types",
                     rule=f"{column}: {unparsed} value(s) did not match "
                          f"{result['format']} -> missing",
                     action="null", column=column, values=int(unparsed))
            amb = ""
            if result["ambiguous"]:
                rl = "; ".join(
                    f"{r['format']} (disagrees on {r['differs']} rows)"
                    for r in result["rivals"]
                    if r["differs"] and r["n_parsed"] >= result["n_parsed"]
                )
                amb = f"  -- AMBIGUOUS: also matched {rl}; some dates may be misread"
            _log(change_log, step="types",
                 rule=f"{column}: parsed as {result['format']} -> {df[column].dtype}"
                      f"{amb}",
                 action="cast", column=column)
            if change_frames is not None:
                reason = f"date parse ({result['format']})"
                if swapped_count:
                    reason += f"; {swapped_count} day/month swap(s) fixed"
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "types", reason))
        if date_columns_parsed:
            transformations.append(f"Parsed date columns: {date_columns_parsed}")
        if date_swaps_repaired:
            transformations.append(
                f"Repaired day/month swaps: {date_swaps_repaired}")

    # 3.6 Text casing (optional) ----------------------------------------- #
    string_columns = _string_columns(df)
    text_case = options["text_case"]
    if text_case and string_columns:
        requested = options["text_case_columns"]
        targets = (
            string_columns if requested is None
            else [c for c in requested if c in string_columns]
        )
        if targets:
            fn = TEXT_CASE_FUNCTIONS[text_case]
            df = df.with_columns([fn(pl.col(c)).alias(c) for c in targets])
            transformations.append(f"Normalized text case to {text_case}")
            _log(change_log, step="text_case",
                 rule=f"text -> {text_case}case", action="fill",
                 note=str(targets))

    # 3.7 Fuzzy value matching (opt-in) -------------------------------- #
    #     "flag"      -> cluster look-alike spellings ("mohammad" ~ "mhmd")
    #                    and add flag_fuzzy_<col> to every non-canonical row
    #     "canonical" -> also rewrite each variant to the cluster's most
    #                    common spelling (logged cell-by-cell)
    #     Runs before DETECTION so canonicalised values feed the categorical
    #     and duplicate checks below.  See app/etl/fuzzy.py.
    fuzzy_clusters = {}
    fuzzy_canonicalized = {}
    if options["fuzzy_dedupe"] in ("flag", "canonical"):
        from app.etl.fuzzy import cluster_values

        requested = options["fuzzy_columns"]
        if requested is None:
            fuzzy_targets = [
                c for c in _role_is("categorical")
                if c in df.columns and df[c].dtype == pl.String
            ]
        else:
            fuzzy_targets = [
                c for c in requested
                if c in df.columns and df[c].dtype == pl.String
            ]
        for column in fuzzy_targets:
            if column in protected:
                continue
            vc = (
                df.select(column)
                .filter(pl.col(column).is_not_null())
                .group_by(column).len()
            )
            counts = dict(zip(vc[column].to_list(), vc["len"].to_list()))
            if len(counts) < 2 or len(counts) > options["fuzzy_max_distinct"]:
                continue
            clusters = [
                cl for cl in cluster_values(
                    counts,
                    threshold=options["fuzzy_similarity_threshold"],
                    max_block=options["fuzzy_max_block"],
                )
                if cl["rows"] >= options["fuzzy_min_cluster_rows"]
            ]
            if not clusters:
                continue

            fuzzy_clusters[column] = [
                {
                    "canonical": cl["canonical"],
                    "variants": [
                        {"value": v, "count": int(k)} for v, k in cl["members"]
                    ],
                    "rows": int(cl["rows"]),
                }
                for cl in clusters
            ]
            variant_to_canon = {
                v: cl["canonical"]
                for cl in clusters for v, _ in cl["members"]
                if v != cl["canonical"]
            }
            non_canonical = list(variant_to_canon)
            flag_series = df[column].is_in(non_canonical).fill_null(False)

            if options["fuzzy_dedupe"] == "canonical":
                before = (
                    df.select([_ROW_ID, column])
                    if change_frames is not None else None
                )
                df = df.with_columns(
                    pl.col(column)
                    .replace_strict(
                        variant_to_canon, default=pl.col(column),
                        return_dtype=pl.String,
                    )
                    .alias(column)
                )
                n_cells = int(sum(counts[v] for v in non_canonical))
                fuzzy_canonicalized[column] = n_cells
                _log(change_log, step="fuzzy",
                     rule=(f"{column}: {len(clusters)} fuzzy cluster(s); "
                           f"{n_cells} value(s) rewritten to the cluster's most "
                           f"common spelling"),
                     action="fill", column=column, values=n_cells)
                if change_frames is not None:
                    change_frames.extend(_diff_cells(
                        before, df.select([_ROW_ID, column]), [column],
                        "fuzzy", "fuzzy match -> canonical spelling"))

            flag_name = f"flag_fuzzy_{column}"
            df = df.with_columns(flag_series.alias(flag_name))
            _log(change_log, step="fuzzy",
                 rule=(f"{column}: value is a fuzzy match of a more common "
                       f"spelling in the same column"),
                 action="flag", column=column,
                 rows=int(flag_series.sum()))
        if fuzzy_clusters:
            transformations.append(
                "Fuzzy value clusters: "
                + ", ".join(
                    f"{c} ({len(v)})" for c, v in fuzzy_clusters.items()
                )
            )

    # 3.7b Intelligent value normalization (opt-in) ------------------- #
    #      Column-aware: "Lebanon" / "LB" / "Leb." / "لبنان" -> "Lebanon",
    #      but "Lebanon" != "Lebanon River".  Only HIGH-confidence (or
    #      verifier-confirmed) groups are rewritten; everything else is left
    #      for review in report["value_normalization"].
    value_normalization = {}
    if options["value_normalization"]:
        from app.etl.normalize import MappingCache, ValueNormalizer
        from app.etl.ai_verify import build_verifier

        cfg = options["value_normalization"]
        cfg = {} if cfg is True else dict(cfg)
        try:
            verifier = build_verifier(cfg.get("verifier"))
        except Exception as exc:  # noqa: BLE001 - verifier is optional
            verifier = None
            _log(change_log, step="value_normalization",
                 rule=f"semantic verifier disabled ({exc})", action="skip")
        cache = MappingCache(cfg["cache_path"]) if cfg.get("cache_path") else None
        column_types = cfg.get("column_types") or {}
        apply_mode = cfg.get("apply", "high")
        # once a "Leb -> Lebanon" mapping is learned it can be applied to every
        # other column of the same kind; on by default in aggressive mode.
        propagate = cfg.get("propagate", apply_mode != "high")
        normalizer = ValueNormalizer(
            verifier=verifier, cache=cache, column_types=column_types,
            thresholds=cfg.get("thresholds") or {}, apply=apply_mode,
            aggressive=bool(cfg.get("aggressive", False)),
        )

        want = cfg.get("columns")
        if want is not None:
            vn_targets = [
                c for c in want
                if c in df.columns and df[c].dtype == pl.String
            ]
        else:
            # auto: every String column that is a label - not an identifier
            # (by name), not long free text.  In aggressive ("fuzz") mode we
            # also take generic text columns; otherwise only ones that infer a
            # known semantic type.
            from app.etl.normalize import infer_column_type as _infer_ctype

            aggressive_cfg = bool(cfg.get("aggressive")) or apply_mode in ("medium", "all")
            n_rows = max(df.height, 1)
            _freetext_name = re.compile(
                r"(^|_)(note|notes|comment|comments|description|desc|remark|"
                r"remarks|detail|details|text|message|body|summary|address|"
                r"bio|about)($|_)", re.I)
            vn_targets = []
            for c in df.columns:
                if (c in protected or df[c].dtype != pl.String
                        or _ID_NAME_RE.search(c)          # id / code / ref / no ...
                        or _freetext_name.search(c)):     # note / comment / desc ...
                    continue
                role = roles_by_name.get(c)
                if role not in ("categorical", "text"):
                    continue
                nn = df[c].drop_nulls()
                nd = nn.n_unique()
                if nd < 2 or nd > 5000:
                    continue
                avg_len = nn.head(500).str.len_chars().mean() or 0
                if avg_len > 60:
                    continue
                if role == "text":
                    # a text column is a "label set" (not free text) when its
                    # values are short OR they repeat.  Non-aggressive also
                    # needs a recognised semantic type.
                    if avg_len > 25 and nd / n_rows > 0.5:
                        continue
                    if not aggressive_cfg:
                        ctype = (column_types.get(c)
                                 or _infer_ctype(c, nn.head(400).to_list())[0])
                        if ctype == "generic":
                            continue
                vn_targets.append(c)

        # phase A: work out every column's mapping
        results = {}
        for column in vn_targets:
            if column in protected:
                continue
            values = df[column].drop_nulls().to_list()
            if len(set(values)) < 2:
                continue
            res = normalizer.normalize_column(
                values, column_name=column,
                column_type=column_types.get(column),
            )
            results[column] = res
            value_normalization[column] = {
                **res["report"],
                "review": res["review"],
                "audit": res["audit"],
            }

        # cross-column: union the mappings of every column of the same type
        by_type = {}
        if propagate:
            for col, res in results.items():
                by_type.setdefault(res["column_type"], {}).update(res["mapping"])

        # phase B: rewrite the frame
        for column, res in results.items():
            mapping = dict(res["mapping"])
            if propagate:
                for src, canon in by_type.get(res["column_type"], {}).items():
                    present = df[column].is_in([src]).any()
                    if present and src not in mapping and src != canon:
                        mapping[src] = canon
            if not mapping:
                continue
            propagated = len(mapping) - len(res["mapping"])
            before = (
                df.select([_ROW_ID, column])
                if change_frames is not None else None
            )
            df = df.with_columns(
                pl.col(column).replace_strict(
                    mapping, default=pl.col(column), return_dtype=pl.String,
                ).alias(column)
            )
            value_normalization[column]["mappings"] = mapping
            value_normalization[column]["values_normalized"] = len(mapping)
            _log(change_log, step="value_normalization",
                 rule=(f"{column}: {len(mapping)} value(s) mapped to a canonical "
                       f"form ({res['column_type']}, apply={apply_mode}"
                       + (f", +{propagated} propagated" if propagated else "")
                       + f"); {res['report']['requires_review']} left for review"),
                 action="fill", column=column, values=len(mapping))
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "value_normalization", "value normalized to canonical form"))
        if value_normalization:
            transformations.append(
                "Value normalization: "
                + ", ".join(
                    f"{c} ({v['values_normalized']}→canonical, "
                    f"{v['requires_review']} review)"
                    for c, v in value_normalization.items()
                )
            )

    # ================================================================= #
    # PHASE 4 - DETECTION   (adds flag_* columns; only the hard facts -
    #                        empty rows and exact duplicates - drop a row)
    # ================================================================= #
    # 4.1 Categorical validation against an expected set --------------- #
    cat_action = options["unexpected_category_action"]
    for column, allowed in (options["expected_categories"] or {}).items():
        if column not in df.columns:
            continue
        allowed = list(allowed)
        mask = pl.col(column).is_not_null() & ~pl.col(column).is_in(allowed)
        df = _apply_row_rule(
            df, mask, action=cat_action,
            flag_name=f"flag_unexpected_category_{column}",
            reason=(
                f"{column}: value outside the expected set "
                f"{allowed[:12]}{' ...' if len(allowed) > 12 else ''}"
            ),
            step="categoricals", dropped_frames=dropped_frames,
            change_log=change_log, column=column, change_frames=change_frames,
        )

    # 4.2 Placeholder tokens ("Undefined", ...) - NOT "Other" ---------- #
    ptokens = list(options["placeholder_tokens"] or [])
    if ptokens and options["placeholder_action"] != "ignore":
        p_action = "null" if options["placeholder_action"] == "null" else "flag"
        for column in _string_columns(df):
            mask = pl.col(column).is_in(ptokens)
            df = _apply_row_rule(
                df, mask, action=p_action,
                flag_name=f"flag_placeholder_{column}",
                reason=f"{column}: soft placeholder value ({ptokens[:6]} ...)",
                step="placeholders", dropped_frames=dropped_frames,
                change_log=change_log, column=column, change_frames=change_frames,
            )

    # 4.3 Numeric range validation (impossible values) --------------- #
    range_action = options["out_of_range_action"]
    bounds = {}
    for column in options["non_negative_columns"]:
        bounds.setdefault(column, {})["min"] = 0
    for column, low in options["min_values"].items():
        bounds.setdefault(column, {})["min"] = low
    for column, high in options["max_values"].items():
        bounds.setdefault(column, {})["max"] = high

    for column, limits in bounds.items():
        if column not in df.columns:
            continue
        mask = pl.lit(False)
        if "min" in limits:
            mask = mask | (pl.col(column) < limits["min"])
        if "max" in limits:
            mask = mask | (pl.col(column) > limits["max"])
        pretty = ", ".join(
            f"{k} {v}" for k, v in limits.items()
        )
        df = _apply_row_rule(
            df, mask, action=range_action,
            flag_name=f"flag_range_{column}",
            reason=f"{column}: outside allowed range ({pretty})",
            step="ranges", dropped_frames=dropped_frames,
            change_log=change_log, column=column, change_frames=change_frames,
        )

    # 4.4 Statistical outliers - identical test on every numeric column -
    #     Exact fence: see _iqr_mad_bounds.  Columns skipped: identifiers,
    #     booleans, anything with an explicit range above, outlier_exclude,
    #     and columns with fewer than outlier_min_unique distinct values.
    if options["outlier_detection"] == "iqr":
        o_action = options["outlier_action"]
        k = options["outlier_iqr_multiplier"]
        interp = options["outlier_quantile_interpolation"]
        o_exclude = set(options["outlier_exclude"]) | set(bounds) | id_like
        for column in _data_columns(df):
            if column in o_exclude or not df[column].dtype.is_numeric():
                continue
            if df[column].dtype == pl.Boolean:
                continue
            series = df[column].drop_nulls()
            if series.n_unique() < options["outlier_min_unique"]:
                continue
            bounds_result = _iqr_mad_bounds(series, k, interp)
            if bounds_result is None:
                continue
            lo, hi, method = bounds_result
            mask = (pl.col(column) < lo) | (pl.col(column) > hi)
            df = _apply_row_rule(
                df, mask, action=o_action,
                flag_name=f"flag_outlier_{column}",
                reason=(
                    f"{column}: {method} outlier - value < {lo:.6g} or > {hi:.6g} "
                    f"(k={k:g}, quantile interp={interp})"
                ),
                step="outliers", dropped_frames=dropped_frames,
                change_log=change_log, column=column, change_frames=change_frames,
            )

    # 4.5 Cross-field logic + positive-sum rules  (plugins from options) --- #
    cf_action = options["cross_field_action"]
    cf_validators = options["cross_field_validators"] or {}
    for name in options["cross_field_rules"] or []:
        spec = cf_validators[name]
        if not all(c in df.columns for c in spec["requires"]):
            _log(change_log, step="cross_field",
                 rule=f"{name}: skipped (columns {spec['requires']} not all present)",
                 action="skip")
            continue
        df = _apply_row_rule(
            df, spec["mask"](), action=cf_action,
            flag_name=f"flag_{name}",
            reason=f"cross-field: {spec['description']}",
            step="cross_field", dropped_frames=dropped_frames,
            change_log=change_log,
        )

    for rule in options["_positive_sum_rules"]:
        present = [c for c in rule["columns"] if c in df.columns]
        if not present:
            continue
        total = pl.sum_horizontal(pl.col(c).fill_null(0) for c in present)
        df = _apply_row_rule(
            df, total <= 0, action=rule["action"],
            flag_name=f"flag_zero_{rule['name']}",
            reason=f"{rule['name']}: {rule['reason']} (columns {present})",
            step="cross_field", dropped_frames=dropped_frames,
            change_log=change_log,
        )

    # 4.6 Remove fully-empty rows (hard fact -> drop) ---------------- #
    if options["drop_empty_rows"]:
        data_cols = _data_columns(df)
        mask = pl.all_horizontal(pl.col(c).is_null() for c in data_cols)
        removed = df.filter(mask)
        if removed.height:
            _capture(dropped_frames, removed, "row is entirely empty")
            df = df.filter(~mask)
            transformations.append("Removed fully-empty rows")
            _log(change_log, step="empty_rows",
                 rule="every data column is missing", action="drop",
                 rows=removed.height)

    # 4.7 Remove exact full-row duplicates (hard fact -> drop) ------- #
    if options["drop_duplicates"]:
        data_cols = _data_columns(df)
        first_seen = df.select(
            pl.struct(data_cols).is_first_distinct().alias("f")
        ).to_series()
        removed = df.filter(~first_seen)
        if removed.height:
            _capture(dropped_frames, removed,
                     "exact full-row duplicate of an earlier row")
            df = df.filter(first_seen)
            transformations.append("Removed exact duplicate rows")
            _log(change_log, step="duplicates",
                 rule="exact full-row duplicate of an earlier row (the first "
                      "occurrence is kept)",
                 action="drop", rows=removed.height)

    # 4.8 Flag near-duplicates (see _near_duplicate_flags for the exact
    #     definition) - never dropped ------------------------------------ #
    near_duplicates_flagged = 0
    if options["flag_near_duplicates"]:
        data_cols = _data_columns(df)
        d = options["near_duplicate_max_differing"]
        if df.height == 0 or len(data_cols) < 2:
            pass
        elif (df.height > options["near_duplicate_max_rows"]
              or len(data_cols) > options["near_duplicate_max_columns"]):
            _log(change_log, step="duplicates",
                 rule=f"near-duplicate scan skipped (>{options['near_duplicate_max_rows']} "
                      f"rows or >{options['near_duplicate_max_columns']} columns)",
                 action="skip")
        else:
            mask, info = _near_duplicate_flags(
                df, data_cols, d, options["near_duplicate_max_combos"]
            )
            if mask is None:
                _log(change_log, step="duplicates",
                     rule=f"near-duplicate scan skipped ({info})", action="skip")
            else:
                near_duplicates_flagged = int(mask.sum())
                if near_duplicates_flagged:
                    df = df.with_columns(mask.alias("flag_near_duplicate"))
                    _log(change_log, step="duplicates",
                         rule=(
                             f"row equals another row on all but <= {d} of the "
                             f"{len(data_cols)} comparison columns "
                             "(nulls compared equal; exact duplicates already "
                             "removed) - flagged, not removed"
                         ),
                         action="flag", rows=near_duplicates_flagged)

    # ================================================================= #
    # PHASE 5 - IMPUTATION + FINALIZE
    # ================================================================= #
    # 5.1 Missing values - ONE rule, per-column overrides need a reason -- #
    missing_values_fixed = 0
    if options["fill_missing"]:
        overrides = options["fill_strategy"]
        numeric_rule = options["fill_numeric_strategy"]
        for column in _data_columns(df):
            null_count = df[column].null_count()
            if null_count == 0:
                continue

            override = overrides.get(column)
            if column in (id_like | ignore_cols) and override is None:
                why = "identifier" if column in id_like else "role=ignore"
                _log(change_log, step="missing_values",
                     rule=f"{column}: {why} column - not imputed",
                     action="skip", column=column, values=int(null_count))
                continue
            if override:
                strategy = override["strategy"]
                reason = override["reason"]
                if (
                    options["require_fill_reason"]
                    and not reason
                    and strategy != "skip"
                ):
                    raise ValueError(
                        f"fill_strategy for {column!r} must include a 'reason'."
                    )
                if strategy == "skip":
                    _log(change_log, step="missing_values",
                         rule=f"{column}: left missing on purpose - "
                              f"{reason or 'no reason recorded'}",
                         action="skip", column=column, values=int(null_count))
                    continue
                value = _fill_value(df[column], strategy, override["value"])
                rule_text = (
                    f"{column}: per-column override ({strategy}"
                    f"{'=' + repr(override['value']) if strategy == 'constant' else ''})"
                    f" - {reason or 'no reason recorded'}"
                )
            elif df[column].dtype.is_numeric():
                strat = _resolve_numeric_strategy(
                    df[column], numeric_rule, options["skew_threshold"]
                )
                value = _fill_value(df[column], strat)
                rule_text = (
                    f"uniform rule: numeric blank -> column {strat}"
                    + (f" (auto -> {strat})" if numeric_rule == "auto" else "")
                )
            elif df[column].dtype == pl.String:
                value = options["missing_string_fill"]
                rule_text = (
                    f"uniform rule: text blank -> {options['missing_string_fill']!r}"
                )
            else:
                value = None
                rule_text = "uniform rule: unsupported dtype - left missing"

            if value is None:
                _log(change_log, step="missing_values",
                     rule=f"{rule_text} (no fill value available)",
                     action="skip", column=column, values=int(null_count))
                continue

            # Keep an integer column integer: a float fill value (e.g. a median
            # of 11.0) would otherwise upcast every value to Float64.
            col_dtype = df[column].dtype
            if col_dtype.is_integer() and isinstance(value, (int, float)):
                try:
                    value = int(round(value))
                except (ValueError, OverflowError):
                    pass

            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                pl.col(column).fill_null(value).cast(col_dtype, strict=False)
                if col_dtype.is_integer()
                else pl.col(column).fill_null(value)
            )
            missing_values_fixed += null_count
            _log(change_log, step="missing_values", rule=rule_text,
                 action="fill", column=column, values=int(null_count))
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "missing_values", rule_text))
        if missing_values_fixed:
            transformations.append("Filled remaining missing values")

    # 5.2 Derived columns  (plugins from options["derivations"]) ------- #
    derived_columns = []
    _derivations = options["derivations"] or {}
    for name in options["derive_columns"] or []:
        spec = _derivations[name]
        output = spec["output"]
        if output in df.columns:
            continue
        missing_inputs = [c for c in spec["requires"] if c not in df.columns]
        if missing_inputs:
            _log(change_log, step="derive",
                 rule=f"{name}: skipped (missing input columns {missing_inputs})",
                 action="skip")
            continue
        try:
            df = df.with_columns(spec["expr"]().alias(output))
        except Exception as exc:  # noqa: BLE001 - report, don't crash the run
            _log(change_log, step="derive",
                 rule=f"{name}: could not build {output} ({exc})", action="skip")
            continue
        derived_columns.append(output)
        _log(change_log, step="derive",
             rule=f"{name}: added '{output}' from {spec['requires']}",
             action="cast", column=output)
    if derived_columns:
        transformations.append(f"Added derived columns: {derived_columns}")

    # 5.3 Type normalization - declared groups + all-integer floats ---- #
    if options["integer_downcast"]:
        for column in _data_columns(df):
            series = df[column]
            if series.dtype != pl.Float64 or series.null_count():
                continue
            non_null = series.drop_nulls()
            if non_null.len() and (non_null == non_null.round(0)).all():
                df = df.with_columns(
                    pl.col(column).round(0).cast(pl.Int64).alias(column)
                )
                _log(change_log, step="types",
                     rule=f"{column}: all-integer float column downcast to Int64",
                     action="cast", column=column)

    for group in options["type_consistency_groups"] or []:
        present = [c for c in group if c in df.columns]
        if len(present) < 2:
            continue
        dtypes = {str(df[c].dtype) for c in present}
        if len(dtypes) == 1:
            continue
        if all(df[c].dtype.is_numeric() for c in present):
            all_int = all(
                df[c].null_count() == 0
                and (
                    df[c].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                                    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
                    or (df[c].drop_nulls() == df[c].drop_nulls().round(0)).all()
                )
                for c in present
            )
            target = pl.Int64 if all_int else pl.Float64
        else:
            target = pl.String
        df = df.with_columns(
            pl.col(c).cast(target, strict=False).alias(c) for c in present
        )
        _log(change_log, step="types",
             rule=f"columns {present} unified to {target}", action="cast",
             note=f"was {sorted(dtypes)}")

    # 5.3b 100%-clean sweep: backfill EVERY remaining null (incl. derived) --- #
    #      numeric -> median/mean (per fill_numeric_strategy), date -> median
    #      date, boolean -> mode, text/id -> mode / missing_string_fill.
    #      Columns with a "skip" fill_strategy are respected.  The
    #      `no_nulls_remain` self-check then guarantees a fully-clean output.
    impute_all_filled = {}
    if options["impute_all"]:
        num_strat = options["fill_numeric_strategy"]
        for column in _data_columns(df):
            null_count = df[column].null_count()
            if null_count == 0:
                continue
            spec = options["fill_strategy"].get(column)
            if spec and spec["strategy"] == "skip":
                continue
            dt = df[column].dtype
            nn = df[column].drop_nulls()
            if dt.is_numeric():
                strat = _resolve_numeric_strategy(
                    df[column], num_strat, options["skew_threshold"]
                )
                value = _fill_value(df[column], strat)
                value = 0 if value is None else value
                if dt.is_integer() and isinstance(value, (int, float)):
                    value = int(round(value))
                why = strat
            elif dt in (pl.Date, pl.Datetime, pl.Time):
                mid = nn.cast(pl.Int64).median()
                value = (
                    pl.Series([int(round(mid))]).cast(dt)[0] if mid is not None
                    else (nn.min() if nn.len() else None)
                )
                why = "median date"
            elif dt == pl.Boolean:
                m = nn.mode()
                value, why = (bool(m[0]) if m.len() else False), "mode"
            else:
                m = nn.mode()
                value = (m.sort()[0] if m.len() else None) or options["missing_string_fill"]
                why = "mode" if m.len() else repr(options["missing_string_fill"])
            if value is None:
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                pl.col(column).fill_null(value).cast(dt, strict=False)
            )
            impute_all_filled[column] = int(null_count)
            missing_values_fixed += null_count
            _log(change_log, step="impute_all",
                 rule=f"{column}: 100%-clean backfill of {null_count} null(s) ({why})",
                 action="fill", column=column, values=int(null_count))
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "impute_all", f"100%-clean backfill ({why})"))
        if impute_all_filled:
            transformations.append(f"100%-clean backfill: {impute_all_filled}")

    # 5.3c Age grouping (opt-in) ------------------------------------- #
    #      Bin the numeric age column into a String column `age_group` holding
    #      the LABEL of the first range it falls in (ranges come from a text
    #      reference file, never hard-coded); no match -> `age_group_out_value`
    #      (default null).  The original age column is left untouched.  Runs
    #      after imputation so `age_group` is never itself imputed.
    age_group_info = None
    if options["age_groups"]:
        ranges = options["age_groups"]
        src = _find_age_column(df)
        out_val = options["age_group_out_value"]
        if not src or src not in df.columns or not df[src].dtype.is_numeric():
            _log(change_log, step="age_group",
                 rule=f"age_group: skipped (no numeric age column"
                      f"{f' {src!r}' if src else ''} found)",
                 action="skip")
        else:
            age = pl.col(src)
            acc = None
            for r in ranges:
                lo, hi = r.get("lo"), r.get("hi")
                hi_incl = r.get("hi_inclusive", True)
                cond = age.is_not_null()
                if lo is not None:
                    cond = cond & (age >= lo)
                if hi is not None:
                    cond = cond & (age <= hi if hi_incl else age < hi)
                label = pl.lit(str(r["label"]))
                acc = (pl.when(cond).then(label) if acc is None
                       else acc.when(cond).then(label))
            otherwise = (pl.lit(str(out_val)) if out_val is not None
                         else pl.lit(None, dtype=pl.String))
            df = df.with_columns(
                (acc.otherwise(otherwise) if acc is not None else otherwise)
                .cast(pl.String).alias("age_group")
            )
            vc = dict(zip(*df.group_by("age_group").len().to_dict(as_series=False).values()))
            per_range = [
                {"label": r["label"], "lo": r.get("lo"), "hi": r.get("hi"),
                 "rows": int(vc.get(str(r["label"]), 0))}
                for r in ranges
            ]
            unmatched = int(
                df.select(pl.col("age_group").is_null().sum()).item()
                if out_val is None
                else (df.select((pl.col("age_group") == pl.lit(str(out_val)))
                                .sum()).item() or 0)
            )
            matched = int(df.height - unmatched)
            age_group_info = {
                "column": "age_group", "source": src,
                "ranges": per_range, "out_value": out_val,
                "matched_rows": matched, "unmatched_rows": unmatched,
            }
            _log(change_log, step="age_group",
                 rule=f"age_group: {src} binned into the {len(ranges)} range(s) "
                      f"from the reference file (first match wins); "
                      f"{matched}/{df.height} rows matched"
                      + ("" if out_val is None else f", rest -> {out_val!r}"),
                 action="cast", column="age_group", values=matched)
            _rest = "null" if out_val is None else repr(out_val)
            transformations.append(
                f"Binned {src} into age_group "
                f"({matched} matched, {unmatched} -> {_rest})"
            )

    # 5.3d Age + gender grouping (opt-in) -------------------------------- #
    #      Add a String column `age_gender_group` from the EXISTING gender
    #      value + age:  female -> Woman (>=18) / Girl (<18);
    #      male -> Man / Boy;  gender missing or not female/male -> Unknown.
    #      Uses the recorded gender, never the person's name.  The original
    #      age / gender columns are left untouched.  Runs after imputation so
    #      the new column is never itself imputed.
    age_gender_info = None
    if options["classify_gender"]:
        gender_src = _find_gender_column(df)
        age_src = _find_age_column(df)
        if not gender_src:
            _log(change_log, step="age_gender_group",
                 rule="age_gender_group: skipped (no gender column found)",
                 action="skip")
        elif not age_src:
            _log(change_log, step="age_gender_group",
                 rule="age_gender_group: skipped (no numeric age column found)",
                 action="skip")
        else:
            distinct = df[gender_src].cast(pl.String).unique().to_list()
            tok_of = {v: _gender_token(v) for v in distinct}
            tok = pl.Series(
                "__g",
                [tok_of.get(v) for v in df[gender_src].cast(pl.String).to_list()],
                dtype=pl.String,
            )
            age = pl.col(age_src)
            adult, child = age >= 18, age < 18
            woman = (pl.when(adult).then(pl.lit("Woman"))
                     .when(child).then(pl.lit("Girl"))
                     .otherwise(pl.lit("Unknown")))
            man = (pl.when(adult).then(pl.lit("Man"))
                   .when(child).then(pl.lit("Boy"))
                   .otherwise(pl.lit("Unknown")))
            df = df.with_columns(
                pl.when(tok == "f").then(woman)
                .when(tok == "m").then(man)
                .otherwise(pl.lit("Unknown"))
                .cast(pl.String).alias("age_gender_group")
            )
            vc = dict(zip(*df.group_by("age_gender_group").len()
                          .to_dict(as_series=False).values()))
            counts = {k: int(vc.get(k, 0))
                      for k in ("Woman", "Girl", "Man", "Boy", "Unknown")}
            classified = df.height - counts["Unknown"]
            age_gender_info = {
                "column": "age_gender_group",
                "gender_source": gender_src, "age_source": age_src,
                "counts": counts,
                "classified_rows": classified,
                "unknown_rows": counts["Unknown"],
            }
            _log(change_log, step="age_gender_group",
                 rule=f"age_gender_group: derived from {gender_src} + {age_src} "
                      f"(Woman/Girl/Man/Boy, else Unknown); "
                      f"{classified}/{df.height} rows classified",
                 action="cast", column="age_gender_group", values=classified)
            transformations.append(
                f"Added age_gender_group from {gender_src} + {age_src} "
                f"({classified} classified, {counts['Unknown']} Unknown)"
            )

    # 5.4 flag_any + flag_count + tidy column order ------------------- #
    flag_columns = sorted(
        c for c in df.columns
        if c.startswith("flag_") and c not in ("flag_any", "flag_count")
    )
    if flag_columns and options["add_flag_any"]:
        df = df.with_columns(
            pl.any_horizontal(pl.col(c) for c in flag_columns).alias("flag_any"),
            pl.sum_horizontal(pl.col(c).cast(pl.Int32) for c in flag_columns)
            .alias("flag_count"),
        )

    indicator_cols = [
        c for c in ("flag_any", "flag_count", *flag_columns) if c in df.columns
    ]
    data_cols = [
        c for c in df.columns
        if c != _ROW_ID and c not in indicator_cols
    ]
    ordered = data_cols + indicator_cols
    if options["keep_row_id"]:
        if row_uuid_map is not None:
            df = (
                df.with_columns(pl.col(_ROW_ID).cast(pl.Int64))
                .join(row_uuid_map, on=_ROW_ID, how="left", maintain_order="left")
                .drop(_ROW_ID)
            )
        else:
            df = df.rename({_ROW_ID: "row_id"})
        ordered = ["row_id"] + ordered
    else:
        df = df.drop(_ROW_ID)
    df = df.select(ordered)

    # 5.5 audit frame (removed rows) + change frame (old -> new cells) -- #
    #     original_row_number always stays the integer origin index; row_id
    #     follows row_id_style (uuid string or the same integer).
    _CHANGES_COLS = ["row_id", "column", "step", "old_value", "new_value", "reason"]
    if dropped_frames:
        audit_df = pl.concat(dropped_frames, how="diagonal_relaxed")
        audit_df = audit_df.rename({_DROP_REASON: "reason"}) if _DROP_REASON in audit_df.columns else audit_df
        if _ROW_ID in audit_df.columns:
            audit_df = audit_df.with_columns(
                pl.col(_ROW_ID).cast(pl.Int64).alias("original_row_number"),
                pl.lit("row_dropped").alias("operation"),
            ).sort(_ROW_ID)                        # origin order
            if row_uuid_map is not None:
                audit_df = (
                    audit_df.with_columns(pl.col(_ROW_ID).cast(pl.Int64))
                    .join(row_uuid_map, on=_ROW_ID, how="left", maintain_order="left")
                    .drop(_ROW_ID)
                )
            else:
                audit_df = audit_df.rename({_ROW_ID: "row_id"})
        front = [c for c in ("row_id", "original_row_number", "operation", "reason")
                 if c in audit_df.columns]
        audit_df = audit_df.select(front + [c for c in audit_df.columns if c not in front])
    else:
        audit_df = pl.DataFrame(schema={
            "row_id": pl.String if row_uuid_map is not None else pl.Int64,
            "original_row_number": pl.Int64,
            "operation": pl.String, "reason": pl.String,
        })

    cell_changes_truncated = False
    _changes_schema = {
        "row_id": pl.String if row_uuid_map is not None else pl.UInt32,
        "column": pl.String, "step": pl.String,
        "old_value": pl.String, "new_value": pl.String, "reason": pl.String,
    }
    if change_frames:
        changes_df = pl.concat(change_frames, how="vertical_relaxed")
        changes_df = changes_df.sort(["row_id", "column", "step"])   # origin order
        cap = options["cell_changes_max"]
        if changes_df.height > cap:
            changes_df = changes_df.head(cap)
            cell_changes_truncated = True
        if row_uuid_map is not None:
            changes_df = (
                changes_df.rename({"row_id": _ROW_ID})
                .with_columns(pl.col(_ROW_ID).cast(pl.Int64))
                .join(row_uuid_map, on=_ROW_ID, how="left", maintain_order="left")
                .drop(_ROW_ID)
                .select(_CHANGES_COLS)
            )
    else:
        changes_df = pl.DataFrame(schema=_changes_schema)

    # -- report ------------------------------------------------------- #
    rows_dropped = sum(
        e["rows_affected"] for e in change_log if e["action"] == "drop"
    )
    values_changed = sum(
        e["values_affected"] for e in change_log
        if e["action"] in ("fill", "null", "cast")
    )
    by_step = {}
    for entry in change_log:
        bucket = by_step.setdefault(
            entry["step"], {"rows_affected": 0, "values_affected": 0, "rules": 0}
        )
        bucket["rows_affected"] += entry["rows_affected"]
        bucket["values_affected"] += entry["values_affected"]
        bucket["rules"] += 1

    report = {
        "original_rows": original_rows,
        "cleaned_rows": df.height,
        "rows_dropped_total": int(rows_dropped),
        "values_changed_total": int(values_changed),
        "duplicates_removed": sum(
            e["rows_affected"] for e in change_log
            if e["step"] == "duplicates" and e["action"] == "drop"
        ),
        "near_duplicates_flagged": int(near_duplicates_flagged),
        "empty_rows_removed": sum(
            e["rows_affected"] for e in change_log if e["step"] == "empty_rows"
        ),
        "missing_values_fixed": int(missing_values_fixed),
        "columns_before": len(schema_before),
        "columns_after": sum(
            1 for c in df.columns
            if c != "row_id" and c not in ("flag_any", "flag_count")
            and not c.startswith("flag_")
        ),
        "columns_dropped": columns_dropped,
        "derived_columns": derived_columns,
        "column_roles": column_roles,
        "role_summary": {
            role: sorted(c for c, r in roles_by_name.items() if r == role)
            for role in sorted(set(roles_by_name.values()))
        },
        "identifier_columns": sorted(id_like),
        "date_columns_parsed": date_columns_parsed,
        "date_parsing": date_parsing,
        "date_swaps_repaired": date_swaps_repaired,
        "date_ambiguous_rows": date_ambiguous_rows,
        "fuzzy_clusters": fuzzy_clusters,
        "fuzzy_canonicalized": fuzzy_canonicalized,
        "value_normalization": value_normalization,
        "learned_rules": {"applied": learned_applied, "failures": learned_failures},
        "unknown_issues": unknown_issues,
        "age_group": age_group_info,
        "age_gender_group": age_gender_info,
        "boolean_columns_normalized": boolean_columns,
        "numeric_text_repaired": numeric_text_cleaned,
        "column_diagnostics": column_diagnostics,
        "schema_before": schema_before,
        "schema_after": {
            c: str(df[c].dtype) for c in df.columns if c != "row_id"
        },
        "flag_columns": [
            c for c in df.columns
            if c.startswith("flag_") and c not in ("flag_any", "flag_count")
        ],
        "flagged_rows": (
            int(df.select(pl.col("flag_any").sum()).item())
            if "flag_any" in df.columns else 0
        ),
        "audit_rows": audit_df.height,
        "cell_changes": changes_df.height,
        "cell_changes_truncated": cell_changes_truncated,
        "execution_order": [
            {"phase": name, "steps": steps} for name, steps in PIPELINE_PHASES
        ],
        "change_log": change_log,
        "change_summary_by_step": by_step,
        "transformations": transformations,
    }

    # ---- spec-canonical report block (stable key names) ---------------- #
    missing_after = {c: int(df[c].null_count()) for c in df.columns if c != "row_id"}
    type_changes = {
        c: {"before": schema_before[c], "after": report["schema_after"].get(c)}
        for c in schema_before
        if c in report["schema_after"] and schema_before[c] != report["schema_after"][c]
    }
    report.update({
        "rows_before": original_rows,
        "rows_after": df.height,
        "rows_removed": int(rows_dropped),
        "columns_before_types": schema_before,
        "columns_after_types": report["schema_after"],
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "type_changes": type_changes,
        "junk_nulled": junk_nulled,
        "numeric_coerced_to_null": numeric_coerced,
        "impute_all_backfilled": impute_all_filled,
        "cleaning_changes": by_step,
        "detection_summary": {
            c: int(df.select(pl.col(c).cast(pl.Int64).sum()).item())
            for c in df.columns if c.startswith("flag_")
            and c not in ("flag_any",)
        },
        "placeholder_summary": {
            e["column"]: e["values_affected"] for e in change_log
            if e["step"] == "placeholders"
        },
        "outlier_summary": {
            e["column"]: e["rows_affected"] for e in change_log
            if e["step"] == "outliers"
        },
        "duplicate_summary": {
            "exact_removed": report["duplicates_removed"],
            "near_flagged": int(near_duplicates_flagged),
        },
    })

    if options["validate_result"]:
        report["validation"] = _validate_result(
            df, original_rows, change_log, options,
            roles_by_name=roles_by_name, id_like=id_like,
            numeric_role_cols=numeric_role_cols,
            date_columns_parsed=date_columns_parsed, audit_df=audit_df,
            impute_all=options["impute_all"],
        )
        report["self_check"] = {
            "passed": report["validation"]["passed"],
            "checks": {
                c["check"]: {
                    "passed": c["passed"],
                    "title": c.get("title") or _check_title(c["check"]),
                    "detail": c["detail"],
                }
                for c in report["validation"]["checks"]
            },
        }
        if options["strict_validation"] and not report["validation"]["passed"]:
            failed_checks = [
                {
                    "check": c["check"],
                    "title": c.get("title") or _check_title(c["check"]),
                    "detail": c["detail"],
                }
                for c in report["validation"]["checks"] if not c["passed"]
            ]
            raise PipelineError(
                "Pipeline self-check failed - no output written.\n  - "
                + "\n  - ".join(
                    f'{c["title"]} ({c["check"]}): {c["detail"]}'
                    for c in failed_checks
                ),
                failed_checks=failed_checks,
                validation=report["validation"],
            )

    # Independent declarative cross-check (pandera).  Advisory only: it records
    # findings in report["schema_validation"] and is deliberately kept OUT of
    # report["self_check"] so strict_validation never aborts a run because of a
    # row the pipeline chose to flag rather than remove.
    if options["schema_validation"]:
        try:
            from app.etl.schema import validate_cleaned_schema

            report["schema_validation"] = validate_cleaned_schema(
                df, options, report,
                id_like=id_like, roles_by_name=roles_by_name,
            )
        except Exception as exc:  # noqa: BLE001 - advisory, must never break a run
            report["schema_validation"] = {
                "enabled": True, "available": False, "passed": None,
                "error": f"schema validation could not run: {exc}",
            }

    return df, report, audit_df, changes_df


# --------------------------------------------------------------------------- #
# Step 9 of the design rules: the pipeline checks its own work.
# --------------------------------------------------------------------------- #
def _validate_result(df, original_rows, change_log, options, *,
                     roles_by_name=None, id_like=None, numeric_role_cols=None,
                     date_columns_parsed=None, audit_df=None, impute_all=False):
    checks = []
    roles_by_name = roles_by_name or {}
    id_like = set(id_like or [])
    date_columns_parsed = list(date_columns_parsed or [])
    # numeric columns the engine actually undertook to convert (a preset can
    # keep a numeric-looking column as text via downcast_exclude / a role pin)
    numeric_role_cols = (
        list(numeric_role_cols) if numeric_role_cols is not None
        else [c for c, r in roles_by_name.items() if r == "numeric"]
    )
    _NUMERIC_DT = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64,
    )

    dropped = sum(e["rows_affected"] for e in change_log if e["action"] == "drop")
    reconciled = (original_rows - dropped) == df.height
    checks.append({
        "check": "row_count_reconciles",
        "passed": reconciled,
        "detail": (
            f"{original_rows} start - {dropped} logged drops "
            f"= {original_rows - dropped}; final rows = {df.height}"
        ),
    })

    # `age_group` is True/null by design - not a column that must be non-null
    _synth = {"row_id"}
    if options.get("age_groups"):
        _synth.add("age_group")
    if options.get("classify_gender"):
        _synth.add("age_gender_group")
    data_cols = [
        c for c in df.columns
        if c not in _synth and not c.startswith("flag_")
    ]

    if options["drop_duplicates"]:
        remaining = int(df.select(data_cols).is_duplicated().sum()) if data_cols else 0
        checks.append({
            "check": "no_exact_duplicates",
            "passed": remaining == 0,
            "detail": f"{remaining} exact duplicate row(s) still present",
        })

    # A null is "documented" if a fill_strategy marks the column skip, OR the
    # change log carries a skip entry for it (identifier column, unparseable
    # date, date/boolean dtype with no meaningful fill, ...).
    documented = {
        c for c, spec in options["fill_strategy"].items()
        if spec["strategy"] == "skip"
    }
    documented |= {
        e["column"] for e in change_log
        if e["action"] == "skip" and e["column"]
    }
    leftover = {c: df[c].null_count() for c in data_cols if df[c].null_count()}
    undocumented = {c: n for c, n in leftover.items() if c not in documented}
    checks.append({
        "check": "no_undocumented_nulls",
        "passed": not undocumented,
        "detail": (
            f"nulls remain without a documented reason: {undocumented}"
            if undocumented
            else f"nulls remain only in columns with a recorded reason: "
                 f"{sorted(set(leftover) & documented) or 'none'}"
        ),
    })

    bad_groups = []
    for group in options["type_consistency_groups"] or []:
        present = [c for c in group if c in df.columns]
        dtypes = {str(df[c].dtype) for c in present}
        if len(dtypes) > 1:
            bad_groups.append({"columns": present, "dtypes": sorted(dtypes)})
    checks.append({
        "check": "column_type_consistency",
        "passed": not bad_groups,
        "detail": (
            f"declared groups on mixed dtypes: {bad_groups}"
            if bad_groups else "all declared column groups share one dtype"
        ),
    })

    float_with_int = [
        c for c in data_cols
        if df[c].dtype == pl.Float64 and df[c].null_count() == 0
        and df[c].drop_nulls().len()
        and (df[c].drop_nulls() == df[c].drop_nulls().round(0)).all()
    ]
    checks.append({
        "check": "no_integer_float_columns",
        "passed": not float_with_int,
        "detail": (
            f"all-integer columns left as Float64: {float_with_int}"
            if float_with_int else "no all-integer float columns"
        ),
    })

    # numeric-role columns must actually be numeric (no strings left behind)
    if options["downcast_numeric_strings"]:
        still_text = [
            c for c in numeric_role_cols
            if c in df.columns and c not in id_like
            and df[c].dtype not in _NUMERIC_DT
        ]
        checks.append({
            "check": "numeric_columns_are_numeric",
            "passed": not still_text,
            "detail": (
                f"columns profiled numeric but still non-numeric: {still_text}"
                if still_text else "every numeric-role column has a numeric dtype"
            ),
        })

    # configured / parsed date columns must be Date or Datetime
    bad_dates = [
        c for c in date_columns_parsed
        if c in df.columns and df[c].dtype not in (pl.Date, pl.Datetime)
    ]
    checks.append({
        "check": "date_columns_are_dates",
        "passed": not bad_dates,
        "detail": (
            f"columns parsed as dates but not Date/Datetime: {bad_dates}"
            if bad_dates else "all parsed date columns are Date/Datetime"
        ),
    })

    # identifier columns must never have been imputed or numerically coerced
    imputed_ids = sorted({
        e["column"] for e in change_log
        if e["column"] in id_like and e["step"] == "missing_values"
        and e["action"] == "fill"
    })
    coerced_ids = [c for c in id_like if c in df.columns and df[c].dtype in _NUMERIC_DT]
    checks.append({
        "check": "identifiers_protected",
        "passed": not imputed_ids and not coerced_ids,
        "detail": (
            f"identifier columns imputed={imputed_ids}, numeric-coerced={coerced_ids}"
            if (imputed_ids or coerced_ids)
            else f"{len(id_like)} identifier column(s) left untouched"
        ),
    })

    # 100%-clean mode: nothing missing anywhere (skip-strategy columns aside)
    if impute_all:
        skip_cols = {
            c for c, spec in options["fill_strategy"].items()
            if spec["strategy"] == "skip"
        }
        remaining = {
            c: int(df[c].null_count()) for c in data_cols
            if df[c].null_count() and c not in skip_cols
        }
        checks.append({
            "check": "no_nulls_remain",
            "passed": not remaining,
            "detail": (
                f"nulls still present after 100%-clean backfill: {remaining}"
                if remaining else "no missing values anywhere in the output"
            ),
        })

    # every removed row carries an audit reason, and the count matches the log
    if audit_df is not None:
        reason_col = next(
            (c for c in ("reason", _DROP_REASON) if c in audit_df.columns), None
        )
        missing_reason = (
            int(audit_df.select(pl.col(reason_col).is_null().sum()).item())
            if reason_col and audit_df.height else 0
        ) if reason_col else audit_df.height
        checks.append({
            "check": "every_dropped_row_has_reason",
            "passed": missing_reason == 0 and audit_df.height == dropped,
            "detail": (
                f"audit rows={audit_df.height}, logged drops={dropped}, "
                f"rows missing a reason={missing_reason}"
            ),
        })

    for c in checks:
        c.setdefault("title", _check_title(c["check"]))

    return {
        "passed": all(c["passed"] for c in checks),
        "reconciled": reconciled,
        "checks": checks,
    }

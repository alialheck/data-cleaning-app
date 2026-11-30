"""Every option of the cleaning engine: defaults, vocabularies and validation."""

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
    # text blanks -> missing_string_fill ("Unknown": says so, invents nothing)
    "fill_missing": True,
    # numbers are never made up by default: a blank age stays blank (and is
    # reported), not the median age.  True = fill with fill_numeric_strategy.
    "impute_numbers": False,
    # "median" | "mean" | "auto" (mean when |skew| < skew_threshold, else median)
    "fill_numeric_strategy": "auto",
    "skew_threshold": 1.0,
    "missing_string_fill": "Unknown",     # the uniform rule for text columns
    "fill_strategy": {},                  # column -> {"strategy","value","reason"}
    "require_fill_reason": False,         # raise if an override omits "reason"
    # 100%-clean mode (opt-in): after the normal fill, backfill EVERY remaining
    # null so the output has no missing values (numeric -> median/mean, date ->
    # median date, boolean -> mode, text/id -> mode / "Unknown").  A
    # `no_nulls_remain` self-check then guarantees it.  Off by default: it
    # invents dates, ids and measurements.
    "impute_all": False,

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


def resolve_options(options):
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
# Options that arrive over HTTP
# --------------------------------------------------------------------------- #
# callables, or resolved by the app itself
_NOT_FROM_REQUESTS = frozenset({
    "cross_field_validators", "derivations", "detect_unknown_issues", "learned_rules",
    "age_groups",
})
# a request may lower a cost limit, never raise it
_CEILINGS = {
    "near_duplicate_max_rows": 250_000, "near_duplicate_max_columns": 60,
    "near_duplicate_max_combos": 4_000, "near_duplicate_max_differing": 3,
    "fuzzy_max_distinct": 5_000, "fuzzy_max_block": 500, "cell_changes_max": 500_000,
    "schema_validation_max_cases": 1_000, "profile_sample_rows": 1_000_000,
}
_MAY_BE_NULL = {
    "unicode_normalize": str, "text_case": str, "text_case_columns": list,
    "date_columns": list, "month_name_columns": list, "fuzzy_dedupe": (str, bool),
    "fuzzy_columns": list, "value_normalization": (bool, dict),
    "age_group_out_value": str,
}
_SCALAR = (str, int, float, bool, type(None))


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _type_error(key, value):
    """Why ``value`` is not acceptable for option ``key``, or None."""
    if key in _MAY_BE_NULL:
        if value is not None and not isinstance(value, _MAY_BE_NULL[key]):
            return "has the wrong type"
    else:
        default = DEFAULT_OPTIONS[key]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                return "must be true or false"
        elif _is_number(default):
            if not _is_number(value) or value != value or abs(value) > 1e12:
                return "must be a number"
            if isinstance(default, int) and value != int(value):
                return "must be a whole number"
            if value < 0:
                return "must not be negative"
        elif not isinstance(value, type(default)):
            return f"must be a {'list' if isinstance(default, list) else 'text' if isinstance(default, str) else 'mapping'}"
    if isinstance(value, list):
        rules = key in ("type_consistency_groups", "require_positive_sum", "positive_sum_rules")
        if not rules and not all(isinstance(v, str) for v in value):
            return "must be a list of texts"
        if key in ("type_consistency_groups", "require_positive_sum") and not all(
                isinstance(g, list) and all(isinstance(v, str) for v in g) for g in value):
            return "must be a list of lists of column names"
        if key == "positive_sum_rules" and not all(
                isinstance(r, dict) and isinstance(r.get("name"), str)
                and isinstance(r.get("columns"), list)
                and all(isinstance(c, str) for c in r["columns"])
                and isinstance(r.get("reason", ""), str)
                and r.get("action", "flag") in ROW_ACTIONS for r in value):
            return "needs entries with 'name' and 'columns'"
    if key in ("min_values", "max_values") and not all(_is_number(v) for v in value.values()):
        return "must map columns to numbers"
    if key == "column_roles" and not all(isinstance(v, str) for v in value.values()):
        return "must map columns to roles"
    if key == "expected_categories" and not all(
            isinstance(v, list) and all(isinstance(x, _SCALAR) for x in v) for v in value.values()):
        return "must map columns to lists of values"
    if key == "fill_strategy" and not all(
            isinstance(v, str) or (isinstance(v, dict) and all(
                isinstance(x, _SCALAR) for x in v.values())) for v in value.values()):
        return "must map columns to strategies"
    if key == "value_normalization" and isinstance(value, dict):
        return _value_normalization_error(value)
    return None


def _value_normalization_error(cfg):
    allowed = {"columns": (list, type(None)), "column_types": dict, "thresholds": dict,
               "apply": str, "propagate": bool, "aggressive": bool, "verifier": (str, type(None))}
    unknown = set(cfg) - set(allowed)
    if unknown:
        return f"cannot set {sorted(unknown)}"
    for key, kind in allowed.items():
        if key in cfg and not isinstance(cfg[key], kind):
            return f"[{key!r}] has the wrong type"
    if not all(isinstance(c, str) for c in cfg.get("columns") or []):
        return "['columns'] must be a list of column names"
    if not all(_is_number(v) for v in (cfg.get("thresholds") or {}).values()):
        return "['thresholds'] must map types to numbers"
    if not all(isinstance(v, str) for v in (cfg.get("column_types") or {}).values()):
        return "['column_types'] must map columns to types"
    return None


def check_request_options(options):
    """Options from a request: the right types, no internals, no raised limits.
    Raises ValueError with a message that can be shown to the user."""
    if not isinstance(options, dict):
        raise ValueError("options must be a mapping.")
    checked = {}
    for key, value in options.items():
        if key in ("age_grouping", "age_group_range"):           # resolved by the app
            if key == "age_group_range" and not isinstance(value, (str, type(None))):
                raise ValueError("age_group_range must be a text.")
        elif key not in DEFAULT_OPTIONS:
            raise ValueError(f"Unknown clean_dataset options: ['{key}']")
        elif key in _NOT_FROM_REQUESTS:
            raise ValueError(f"{key} cannot be set here.")
        else:
            problem = _type_error(key, value)
            if problem:
                raise ValueError(f"{key} {problem}.")
            if key in _CEILINGS:
                value = min(value, _CEILINGS[key])
        checked[key] = value
    return checked

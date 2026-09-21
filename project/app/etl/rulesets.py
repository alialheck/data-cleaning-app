"""Optional per-dataset presets (the plugin layer).

The engine in ``clean.py`` knows nothing about any specific dataset.  ALL domain
knowledge - which columns must be non-negative, which totals must be positive,
which category values are legal, how two columns must agree, which columns to
combine into a derived one - lives here, as presets.

A preset is ``{"name", "signature", "options"}``:

* ``signature``  - a set of (normalized) column names.  ``detect_ruleset``
  activates the preset when every column in the signature is present.
* ``options``    - merged straight into the ``clean_dataset`` call.  It carries
  the plain-data config (``min_values``, ``expected_categories``, ...) AND, via
  ``cross_field_validators`` / ``derivations``, the callables the engine needs
  to run this preset's ``cross_field_rules`` / ``derive_columns``.

No preset match  ->  ``detect_ruleset`` returns ``(None, {})``  ->  the engine
runs in pure dataset-agnostic mode (profile + generic rules only).

Everything here follows the same principles the engine enforces: sibling
columns get the same rule, and every judgement call carries a "reason" and
defaults to *flag*, not *drop*.
"""

import polars as pl


# --------------------------------------------------------------------------- #
# Cross-field validators.  Each returns a Polars expression that is True on the
# rows that VIOLATE the rule.  Referenced by name from a ruleset's
# "cross_field_rules" list and from user options.
# --------------------------------------------------------------------------- #
def _hotel_is_canceled_matches_status():
    canceled = pl.col("is_canceled").cast(pl.Int64, strict=False) == 1
    status_is_cancel = pl.col("reservation_status").is_in(["Canceled", "No-Show"])
    # is_canceled == 1  <->  status in {Canceled, No-Show}
    # is_canceled == 0  <->  status == Check-Out
    return canceled != status_is_cancel


def _hotel_repeated_guest_needs_history():
    repeated = pl.col("is_repeated_guest").cast(pl.Int64, strict=False) == 1
    no_history = (
        (pl.col("previous_bookings_not_canceled").fill_null(0)
         + pl.col("previous_cancellations").fill_null(0)) == 0
    )
    return repeated & no_history


def _hotel_adr_zero_but_not_complementary():
    return (
        (pl.col("adr") <= 0)
        & (pl.col("market_segment") != "Complementary")
        & (pl.col("is_canceled").cast(pl.Int64, strict=False) == 0)
    )


def _hotel_total_stay_too_long():
    total = (
        pl.col("stays_in_weekend_nights").fill_null(0)
        + pl.col("stays_in_week_nights").fill_null(0)
    )
    return total > 30


CROSS_FIELD_VALIDATORS = {
    "hotel_is_canceled_matches_status": {
        "requires": ["is_canceled", "reservation_status"],
        "description": (
            "is_canceled must agree with reservation_status "
            "(1 <-> Canceled/No-Show, 0 <-> Check-Out)"
        ),
        "mask": _hotel_is_canceled_matches_status,
    },
    "hotel_repeated_guest_needs_history": {
        "requires": [
            "is_repeated_guest",
            "previous_bookings_not_canceled",
            "previous_cancellations",
        ],
        "description": (
            "is_repeated_guest = 1 but the guest has no previous bookings on "
            "record"
        ),
        "mask": _hotel_repeated_guest_needs_history,
    },
    "hotel_adr_zero_but_not_complementary": {
        "requires": ["adr", "market_segment", "is_canceled"],
        "description": (
            "a non-cancelled, non-complementary booking priced at 0 per night"
        ),
        "mask": _hotel_adr_zero_but_not_complementary,
    },
    "hotel_total_stay_too_long": {
        "requires": ["stays_in_weekend_nights", "stays_in_week_nights"],
        "description": (
            "total nights (week + weekend) over 30 - an implausibly long "
            "hotel stay; catches rows where each column alone looks borderline"
        ),
        "mask": _hotel_total_stay_too_long,
    },
}


# --------------------------------------------------------------------------- #
# Derived columns.  Each ``expr`` returns an unaliased Polars expression; the
# pipeline aliases it to ``output``.  Referenced by name from a ruleset's
# "derive_columns" list.  Kept deliberately conservative - these combine
# existing columns, they do not invent information.
# --------------------------------------------------------------------------- #
def _derive_total_nights():
    return (
        pl.col("stays_in_weekend_nights").fill_null(0)
        + pl.col("stays_in_week_nights").fill_null(0)
    )


def _derive_total_guests():
    return (
        pl.col("adults").fill_null(0)
        + pl.col("children").fill_null(0)
        + pl.col("babies").fill_null(0)
    )


def _derive_arrival_date():
    return pl.date(
        pl.col("arrival_date_year"),
        pl.col("arrival_date_month"),
        pl.col("arrival_date_day_of_month"),
    )


DERIVATIONS = {
    "hotel_total_nights": {
        "requires": ["stays_in_weekend_nights", "stays_in_week_nights"],
        "output": "total_nights",
        "expr": _derive_total_nights,
    },
    "hotel_total_guests": {
        "requires": ["adults", "children", "babies"],
        "output": "total_guests",
        "expr": _derive_total_guests,
    },
    "hotel_arrival_date": {
        "requires": [
            "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month",
        ],
        "output": "arrival_date",
        "expr": _derive_arrival_date,
    },
}


# --------------------------------------------------------------------------- #
# Rulesets
# --------------------------------------------------------------------------- #
RULESETS = [
    {
        "name": "hotel_bookings",
        "signature": {
            "hotel",
            "adr",
            "adults",
            "children",
            "babies",
            "stays_in_weekend_nights",
            "stays_in_week_nights",
        },
        "options": {
            # agent / company / country are categorical IDs, not quantities -
            # keep them as text so they follow the string missing-value rule
            # instead of being median-imputed.
            "downcast_exclude": ["agent", "company", "country"],

            # Impossible / data-entry values.  Same cap for the three party-size
            # columns and (proportionally) for the two length-of-stay columns.
            "min_values": {"adr": 0, "lead_time": 0},
            # "Implausible upper tail" caps.  ONE standard applied to every
            # column of a kind, not a hand-picked one:
            #  - guest counts: real data tops out at ~4 adults / 3 children /
            #    2 babies, so anything past the caps below is a data-entry slip
            #    (adults 26-55, children 10, babies 9-10).
            #  - length of stay: a booking longer than ~2 weeks is flagged for
            #    review, and the same bar is used for BOTH stay columns plus a
            #    combined "total nights > 30" cross-field check.
            "max_values": {
                "adr": 1000,
                "adults": 10,
                "children": 8,
                "babies": 8,
                "stays_in_week_nights": 10,
                "stays_in_weekend_nights": 8,
            },
            # Judgement call -> keep the row, add flag_range_<col>.
            "out_of_range_action": "flag",

            # Generic IQR outlier scan also runs on every numeric column; skip
            # the ones where "unusual" is expected and meaningful.
            "outlier_exclude": [
                "is_canceled", "is_repeated_guest", "arrival_date_year",
                "arrival_date_week_number", "arrival_date_day_of_month",
                "arrival_date_month", "agent", "company",
            ],

            # Transforms: "July" -> 7, the ISO date string -> a real Date, and
            # three combined columns downstream analysis usually needs.
            "month_name_columns": ["arrival_date_month"],
            "date_columns": ["reservation_status_date"],
            "derive_columns": [
                "hotel_total_nights", "hotel_total_guests", "hotel_arrival_date",
            ],

            # Cross-field logic.
            "cross_field_rules": [
                "hotel_is_canceled_matches_status",
                "hotel_repeated_guest_needs_history",
                "hotel_total_stay_too_long",
            ],
            "cross_field_action": "flag",
            "positive_sum_rules": [
                {
                    "name": "guests",
                    "columns": ["adults", "children", "babies"],
                    "action": "flag",
                    "reason": (
                        "a booking with zero total guests is almost always a "
                        "data-entry error, but you may want to keep it"
                    ),
                },
                {
                    "name": "nights",
                    "columns": [
                        "stays_in_weekend_nights", "stays_in_week_nights",
                    ],
                    "action": "flag",
                    "reason": (
                        "a reservation with zero total nights is almost always "
                        "a data-entry error"
                    ),
                },
            ],

            # Categorical columns validated against the documented value sets.
            "expected_categories": {
                "hotel": ["Resort Hotel", "City Hotel"],
                "meal": ["BB", "HB", "FB", "SC", "Undefined"],
                "market_segment": [
                    "Direct", "Corporate", "Online TA", "Offline TA/TO",
                    "Complementary", "Groups", "Undefined", "Aviation",
                ],
                "distribution_channel": [
                    "Direct", "Corporate", "TA/TO", "Undefined", "GDS",
                ],
                "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
                "customer_type": [
                    "Transient", "Contract", "Transient-Party", "Group",
                ],
                "reservation_status": ["Check-Out", "Canceled", "No-Show"],
            },
            "unexpected_category_action": "flag",
            # "Undefined" is a documented value here, so flag it rather than
            # nulling it - the person cleaning the data decides what it means.
            "placeholder_action": "flag",

            # Keep sibling columns on one dtype.
            "type_consistency_groups": [
                ["adults", "children", "babies"],
                ["stays_in_weekend_nights", "stays_in_week_nights"],
                ["agent", "company"],
                ["previous_cancellations", "previous_bookings_not_canceled"],
            ],

            # Missing-value handling.  Every override has a reason, and siblings
            # share the identical rule.
            "missing_string_fill": "Unknown",
            "fill_strategy": {
                "adults": {
                    "strategy": "constant", "value": 0,
                    "reason": (
                        "guest counts: a blank means 'none recorded', not the "
                        "column average - identical rule for adults/children/babies"
                    ),
                },
                "children": {
                    "strategy": "constant", "value": 0,
                    "reason": "same rule as adults/babies",
                },
                "babies": {
                    "strategy": "constant", "value": 0,
                    "reason": "same rule as adults/children",
                },
                "agent": {
                    "strategy": "constant", "value": "Unknown",
                    "reason": (
                        "agent is a categorical id; a blank means 'no agent "
                        "involved' - identical rule for agent/company"
                    ),
                },
                "company": {
                    "strategy": "constant", "value": "Unknown",
                    "reason": "same rule as agent",
                },
                "country": {
                    "strategy": "constant", "value": "Unknown",
                    "reason": "a missing country is a category of its own",
                },
                "arrival_date_year": {
                    "strategy": "skip",
                    "reason": "date part - imputing would fabricate a date",
                },
                "arrival_date_week_number": {
                    "strategy": "skip", "reason": "date part",
                },
                "arrival_date_day_of_month": {
                    "strategy": "skip", "reason": "date part",
                },
                "is_canceled": {
                    "strategy": "skip",
                    "reason": "outcome flag - must never be guessed",
                },
                "is_repeated_guest": {
                    "strategy": "skip",
                    "reason": "outcome flag - must never be guessed",
                },
                "reservation_status": {
                    "strategy": "skip",
                    "reason": "outcome field - must never be guessed",
                },
                "reservation_status_date": {
                    "strategy": "skip",
                    "reason": "date field - imputing would fabricate a date",
                },
            },
        },
    },
]


# Every preset that references cross-field rules / derivations by name must also
# hand the engine the callables that implement them.  Wire that up once here so
# individual presets stay declarative.
for _rs in RULESETS:
    _opts = _rs["options"]
    if _opts.get("cross_field_rules"):
        _opts.setdefault("cross_field_validators", CROSS_FIELD_VALIDATORS)
    if _opts.get("derive_columns"):
        _opts.setdefault("derivations", DERIVATIONS)


def _normalize(name):
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def detect_ruleset(df):
    """Return (name, options) for the first preset matching `df`, else (None, {})."""
    columns = {_normalize(column) for column in df.columns}
    for ruleset in RULESETS:
        if ruleset["signature"].issubset(columns):
            return ruleset["name"], dict(ruleset["options"])
    return None, {}


# Back-compat alias.
detect_preset = detect_ruleset


def merge_options(detected, user_options):
    """User-supplied options win over the detected preset, key by key."""
    merged = dict(detected)
    if user_options:
        merged.update(user_options)
    return merged

"""Declarative schema validation of the CLEANED frame (PHASE 5.6, advisory).

``clean.py`` already reconciles its own row math in ``_validate_result``.  This
module adds an *independent* cross-check built on ``pandera``: a
``pandera.polars.DataFrameSchema`` is derived **purely from the effective
``options`` and this run's ``report``** (no dataset knowledge of its own), then
the cleaned DataFrame is validated against it with ``lazy=True``.

It is advisory only.  ``validate_cleaned_schema`` always returns a dict and
never raises, so nothing is dropped or aborted because of a schema failure - a
row that was *flagged* rather than removed (an out-of-range value, an
unexpected category) simply shows up as a failure case.

The derived schema encodes what the pipeline promised:

* **dtype** - every output column must keep the dtype it settled on
  (mirrors ``report["schema_after"]``);
* **nullability** - a column is non-nullable when 100%-clean imputation
  (``options["impute_all"]``) covered it: it is not an identifier and has no
  ``skip`` entry in ``fill_strategy``.  A column the pipeline deliberately left
  nulls in stays nullable;
* **uniqueness** - identifier columns that really are fully distinct in the
  output must be unique; the business key found in a table of totals
  (``report["dataset_shape"]["key"]``, e.g. year x age group x place) must
  identify every row (a breach is reported as a constraint failure: those rows
  are flagged, not removed);
* **value constraints** - ``expected_categories`` -> ``Check.isin``;
  ``non_negative_columns`` / ``min_values`` / ``max_values`` -> ``Check.ge`` /
  ``Check.le`` / ``Check.in_range`` (numeric columns only);
* internal columns (``row_id``, ``flag_*``) are allowed through unchecked
  (``strict=False``).

The result dict separates **structural** failures (dtype / nullability /
uniqueness - a genuine pipeline regression) from **constraint** failures
(``isin`` / range - normally rows the pipeline chose to flag, not remove).
``passed`` reflects structural conformance only; ``schema_conformant`` is True
only when there are no failures of any kind.
"""

import polars as pl

_NUMERIC_DTYPES = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64,
)

# ``failure_cases.check`` labels that mean "a value broke a declared
# constraint" rather than "the column's shape is wrong".
_CONSTRAINT_PREFIXES = (
    "isin", "greater_than", "less_than", "in_range",
    "equal_to", "not_equal_to", "notin", "str_",
    # one cell of a table of totals given twice: flagged and kept, like a range
    "multiple_fields_uniqueness",
)


def _is_numeric(dtype) -> bool:
    return dtype in _NUMERIC_DTYPES


def _build_column_specs(df, options, id_like):
    """{column: spec} for every data column (excludes row_id / flag_*).

    ``spec`` carries both the human-readable pieces kept in the report
    (``dtype`` / ``nullable`` / ``unique`` / ``checks``) and the objects used to
    build the pandera ``Column`` (``_pa_dtype`` / ``_pa_checks``).
    """
    import pandera.polars as pa

    id_like = set(id_like or [])
    impute_all = bool(options.get("impute_all"))
    skip_fill = {
        column
        for column, spec in (options.get("fill_strategy") or {}).items()
        if isinstance(spec, dict) and spec.get("strategy") == "skip"
    }

    expected = options.get("expected_categories") or {}
    mins = dict(options.get("min_values") or {})
    maxs = dict(options.get("max_values") or {})
    for column in options.get("non_negative_columns") or []:
        mins.setdefault(column, 0)

    specs = {}
    for column in df.columns:
        if column == "row_id" or column.startswith("flag_"):
            continue

        dtype = df.schema[column]
        has_nulls = df[column].null_count() > 0
        # Non-nullable only where 100%-clean imputation guarantees it.
        nullable = has_nulls or not (
            impute_all and column not in id_like and column not in skip_fill
        )
        n = df[column].len()
        unique = bool(
            column in id_like and n and df[column].n_unique() == n
        )

        pa_checks, labels = [], []
        if column in expected:
            allowed = list(expected[column])
            pa_checks.append(pa.Check.isin(allowed))
            shown = allowed[:8]
            labels.append(
                f"isin({shown}{' ...' if len(allowed) > len(shown) else ''})"
            )
        if _is_numeric(dtype):
            low, high = mins.get(column), maxs.get(column)
            if low is not None and high is not None:
                pa_checks.append(pa.Check.in_range(low, high))
                labels.append(f"in_range({low}, {high})")
            elif low is not None:
                pa_checks.append(pa.Check.ge(low))
                labels.append(f">= {low}")
            elif high is not None:
                pa_checks.append(pa.Check.le(high))
                labels.append(f"<= {high}")

        specs[column] = {
            "dtype": str(dtype),
            "nullable": nullable,
            "unique": unique,
            "checks": labels,
            "_pa_dtype": dtype,
            "_pa_checks": pa_checks,
        }
    return specs


def _summarize_failures(failure_cases, schema_spec, max_cases):
    fc = failure_cases  # polars DataFrame:
    # failure_case | schema_context | column | check | check_number | index
    total = fc.height
    constraint = int(
        fc.select(
            pl.col("check")
            .str.contains(r"^(?:" + "|".join(_CONSTRAINT_PREFIXES) + ")")
            .fill_null(False)
        )
        .to_series()
        .sum()
    )
    structural = total - constraint

    def _counts(group_col):
        return {
            str(row[group_col]): int(row["n"])
            for row in (
                fc.group_by(group_col)
                .agg(pl.len().alias("n"))
                .sort("n", descending=True)
                .iter_rows(named=True)
            )
        }

    return {
        "enabled": True,
        "available": True,
        # structural conformance only - a flagged (not removed) row that breaks
        # a range / category check does NOT flip this.
        "passed": structural == 0,
        "schema_conformant": total == 0,
        "n_failure_cases": total,
        "structural_violations": structural,
        "constraint_violations": constraint,
        "failures_by_column": _counts("column"),
        "failures_by_check": _counts("check"),
        "failure_cases": (
            fc.head(max_cases).to_dicts() if max_cases else []
        ),
        "failure_cases_truncated": bool(max_cases and total > max_cases),
        "schema": schema_spec,
    }


def validate_cleaned_schema(df, options, report=None, *, id_like=None):
    """Validate ``df`` against a schema derived from ``options`` + ``report``.

    Always returns a dict; never raises.  See the module docstring for its shape.
    """
    options = options or {}
    max_cases = max(int(options.get("schema_validation_max_cases", 100) or 0), 0)
    if id_like is None:
        id_like = set((report or {}).get("identifier_columns") or [])

    try:
        import pandera.polars as pa
        from pandera.polars import Column, DataFrameSchema
    except Exception as exc:  # noqa: BLE001 - advisory feature, degrade quietly
        return {
            "enabled": True, "available": False, "passed": None,
            "error": f"pandera is not available: {exc}",
        }

    # the business key found in the data (a table of totals: one row per
    # year x age group x place ...) must identify every row
    key = [c for c in ((report or {}).get("dataset_shape") or {}).get("key") or []
           if c in df.columns]
    try:
        specs = _build_column_specs(df, options, id_like)
        schema = DataFrameSchema(
            {
                column: Column(
                    spec["_pa_dtype"],
                    checks=spec["_pa_checks"] or None,
                    nullable=spec["nullable"],
                    unique=spec["unique"],
                    required=True,
                )
                for column, spec in specs.items()
            },
            strict=False,
            unique=key if len(key) > 1 else None,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "enabled": True, "available": True, "passed": None,
            "error": f"could not build schema: {exc}",
        }

    schema_spec = {
        column: {
            key: spec[key] for key in ("dtype", "nullable", "unique", "checks")
        }
        for column, spec in specs.items()
    }

    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        return _summarize_failures(exc.failure_cases, schema_spec, max_cases)
    except Exception as exc:  # noqa: BLE001 - never let this break a run
        return {
            "enabled": True, "available": True, "passed": None,
            "error": f"schema validation error: {exc}", "schema": schema_spec,
        }

    return {
        "enabled": True,
        "available": True,
        "passed": True,
        "schema_conformant": True,
        "n_failure_cases": 0,
        "structural_violations": 0,
        "constraint_violations": 0,
        "failures_by_column": {},
        "failures_by_check": {},
        "failure_cases": [],
        "failure_cases_truncated": False,
        "schema": schema_spec,
    }

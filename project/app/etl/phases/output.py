"""Phase 5.4 - 5.6 - column order, audit frames, report."""

import polars as pl

from app.etl.run import PIPELINE_PHASES, Run
from app.etl.values import _DROP_REASON, _ROW_ID


def arrange(run: Run) -> None:
    """5.4 Combined flags and column order."""
    df = run.df
    options = run.options
    row_uuid_map = run.row_uuid_map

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
    run.df = df


def audit_frames(run: Run) -> None:
    """5.5 Removed rows and changed cells, with reasons."""
    change_frames = run.change_frames
    dropped_frames = run.dropped_frames
    options = run.options
    row_uuid_map = run.row_uuid_map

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
    run.audit_df = audit_df
    run.cell_changes_truncated = cell_changes_truncated
    run.changes_df = changes_df


def build_report(run: Run) -> None:
    """The full machine-readable report."""
    age_gender_info = run.age_gender_info
    age_group_info = run.age_group_info
    audit_df = run.audit_df
    boolean_columns = run.boolean_columns
    cell_changes_truncated = run.cell_changes_truncated
    change_log = run.change_log
    changes_df = run.changes_df
    column_diagnostics = run.column_diagnostics
    column_roles = run.column_roles
    columns_dropped = run.columns_dropped
    date_ambiguous_rows = run.date_ambiguous_rows
    date_columns_parsed = run.date_columns_parsed
    date_parsing = run.date_parsing
    date_swaps_repaired = run.date_swaps_repaired
    derived_columns = run.derived_columns
    df = run.df
    fuzzy_canonicalized = run.fuzzy_canonicalized
    fuzzy_clusters = run.fuzzy_clusters
    id_like = run.id_like
    impute_all_filled = run.impute_all_filled
    junk_nulled = run.junk_nulled
    learned_applied = run.learned_applied
    learned_failures = run.learned_failures
    missing_before = run.missing_before
    missing_values_fixed = run.missing_values_fixed
    near_duplicates_flagged = run.near_duplicates_flagged
    numeric_coerced = run.numeric_coerced
    numeric_text_cleaned = run.numeric_text_cleaned
    original_rows = run.original_rows
    roles_by_name = run.roles_by_name
    schema_before = run.schema_before
    transformations = run.transformations
    unknown_issues = run.unknown_issues
    value_normalization = run.value_normalization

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
        "dataset_shape": getattr(run, "shape", None),
        "repeated_periods": getattr(run, "repeated_periods", []),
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
        "recomputed_from_other_columns": getattr(run, "recomputed", {}),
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
    run.report = report

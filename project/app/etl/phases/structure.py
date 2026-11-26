"""Phase 1 - structure."""

import polars as pl

from app.etl.run import Run, _log, _uuid4_batch
from app.etl.values import _ROW_ID, _data_columns, standardize_name


def structure(run: Run) -> None:
    """Phase 1: names, row ids, column diagnostics (no cell value is touched)."""
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

    # 1.1 Standardize column names --------------------------------------- #
    if options["standardize_columns"]:
        new_columns, used = {}, set()
        for column in df.columns:
            base = new_name = standardize_name(column)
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

    # 1.1b Names the engine itself writes: an incoming column keeps its values
    #      under another name (so a file that was already cleaned can be cleaned
    #      again without mixing up old and new results).
    reserved = {}
    for column in df.columns:
        if column == "row_id" and options["keep_row_id"]:
            target = "original_row_id"
        elif column.startswith("flag_"):
            target = "source_" + column
        else:
            continue
        while target in df.columns or target in reserved.values():
            target += "_1"
        reserved[column] = target
    if reserved:
        df = df.rename(reserved)
        _log(change_log, step="columns",
             rule="column name used by the engine -> renamed, values kept",
             action="rename", values=len(reserved), note=str(reserved))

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
    run.column_diagnostics = column_diagnostics
    run.columns_dropped = columns_dropped
    run.df = df
    run.missing_before = missing_before
    run.row_uuid_map = row_uuid_map
    run.schema_before = schema_before

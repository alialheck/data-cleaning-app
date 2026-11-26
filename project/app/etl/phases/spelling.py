"""Phase 3.7 - optional spelling unification."""

import re

import polars as pl

from app.etl.run import Run, _diff_cells, _log, _with_role
from app.etl.values import _ID_NAME_RE, _ROW_ID


def fuzzy_values(run: Run) -> None:
    """3.7 Optional clustering of look-alike spellings."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    options = run.options
    protected = run.protected
    roles_by_name = run.roles_by_name
    transformations = run.transformations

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
                c for c in _with_role(roles_by_name, "categorical")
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
    run.df = df
    run.fuzzy_canonicalized = fuzzy_canonicalized
    run.fuzzy_clusters = fuzzy_clusters


def canonical_values(run: Run) -> None:
    """3.7b Optional column-aware canonical values."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    options = run.options
    protected = run.protected
    roles_by_name = run.roles_by_name
    transformations = run.transformations

    # 3.7b Intelligent value normalization (opt-in) ------------------- #
    #      Column-aware: "Lebanon" / "LB" / "Leb." / "لبنان" -> "Lebanon",
    #      but "Lebanon" != "Lebanon River".  Only HIGH-confidence (or
    #      verifier-confirmed) groups are rewritten; everything else is left
    #      for review in report["value_normalization"].
    value_normalization = {}
    if options["value_normalization"]:
        from app.etl.ai_verify import build_verifier
        from app.etl.normalize import MappingCache, ValueNormalizer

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
    run.df = df
    run.value_normalization = value_normalization

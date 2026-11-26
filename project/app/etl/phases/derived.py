"""Phase 5.3c / d - optional age and gender groups."""

import re

import polars as pl

from app.etl.run import Run, _log
from app.etl.values import _ID_NAME_RE, _data_columns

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


MIN_GENDER_SHARE = 0.6     # of filled values that must read as female / male
MIN_AGE_SHARE = 0.95       # of filled ages that must be 0 - 120


def _not_people(df, gender_src, age_src):
    """Why the columns do not describe people's gender and age, or ``None``.

    A column called "النوع" (type) or "sex_ratio" is matched by name only; its
    values decide.  The share is taken over distinct values weighted by rows,
    so a few typos do not switch the feature off."""
    values = df[gender_src].cast(pl.String).drop_nulls()
    if values.len() == 0:
        return f"{gender_src} is empty"
    counts = values.value_counts()
    known = sum(n for v, n in counts.iter_rows() if _gender_token(v))
    if known / values.len() < MIN_GENDER_SHARE:
        return (f"only {known / values.len():.0%} of {gender_src} reads as female / male, "
                "so it does not look like a gender column")
    ages = df[age_src].drop_nulls()
    if ages.len() and ((ages >= 0) & (ages <= 120)).mean() < MIN_AGE_SHARE:
        return f"{age_src} is not an age in years (values outside 0-120)"
    return None


def _free_name(df, name):
    """``name``, or the next free one: an incoming column is never replaced."""
    taken, n = name, 1
    while taken in df.columns:
        n += 1
        taken = f"{name}_{n}"
    return taken


def age_groups(run: Run) -> None:
    """5.3c Optional age ranges from the reference file."""
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

    age_group_info = None
    age_group_col = _free_name(df, "age_group")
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
                .cast(pl.String).alias(age_group_col)
            )
            vc = dict(zip(*df.group_by(age_group_col).len().to_dict(as_series=False).values()))
            per_range = [
                {"label": r["label"], "lo": r.get("lo"), "hi": r.get("hi"),
                 "rows": int(vc.get(str(r["label"]), 0))}
                for r in ranges
            ]
            unmatched = int(
                df.select(pl.col(age_group_col).is_null().sum()).item()
                if out_val is None
                else (df.select((pl.col(age_group_col) == pl.lit(str(out_val)))
                                .sum()).item() or 0)
            )
            matched = int(df.height - unmatched)
            age_group_info = {
                "column": age_group_col, "source": src,
                "ranges": per_range, "out_value": out_val,
                "matched_rows": matched, "unmatched_rows": unmatched,
            }
            _log(change_log, step="age_group",
                 rule=f"age_group: {src} binned into the {len(ranges)} range(s) "
                      f"from the reference file (first match wins); "
                      f"{matched}/{df.height} rows matched"
                      + ("" if out_val is None else f", rest -> {out_val!r}"),
                 action="cast", column=age_group_col, values=matched)
            _rest = "null" if out_val is None else repr(out_val)
            transformations.append(
                f"Binned {src} into {age_group_col} "
                f"({matched} matched, {unmatched} -> {_rest})"
            )
    run.age_group_info = age_group_info
    run.df = df


def age_gender_groups(run: Run) -> None:
    """5.3d Optional Woman / Girl / Man / Boy from recorded gender and age."""
    age_gender_col = _free_name(run.df, "age_gender_group")
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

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
        elif reason := _not_people(df, gender_src, age_src):
            _log(change_log, step="age_gender_group",
                 rule=f"age_gender_group: skipped ({reason})", action="skip")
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
                .cast(pl.String).alias(age_gender_col)
            )
            vc = dict(zip(*df.group_by(age_gender_col).len()
                          .to_dict(as_series=False).values()))
            counts = {k: int(vc.get(k, 0))
                      for k in ("Woman", "Girl", "Man", "Boy", "Unknown")}
            classified = df.height - counts["Unknown"]
            age_gender_info = {
                "column": age_gender_col,
                "gender_source": gender_src, "age_source": age_src,
                "counts": counts,
                "classified_rows": classified,
                "unknown_rows": counts["Unknown"],
            }
            _log(change_log, step="age_gender_group",
                 rule=f"age_gender_group: derived from {gender_src} + {age_src} "
                      f"(Woman/Girl/Man/Boy, else Unknown); "
                      f"{classified}/{df.height} rows classified",
                 action="cast", column=age_gender_col, values=classified)
            transformations.append(
                f"Added {age_gender_col} from {gender_src} + {age_src} "
                f"({classified} classified, {counts['Unknown']} Unknown)"
            )
    run.age_gender_info = age_gender_info
    run.df = df

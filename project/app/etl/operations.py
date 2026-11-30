"""Rules for numbers the engine cannot read, and the trusted steps they use.

A ``number_format`` rule turns values such as ``"1.250,75"``, ``"١٢٫٥"`` or
``"1 200"`` - in a column that is otherwise numbers - into plain numbers.  Its
spec is exactly one of (checked by Pydantic, nothing else is accepted):

    {"ops":  [...]}       declarative: trusted operations, run here with Polars
    {"code": "def clean(value): ..."}   AI-written; runs ONLY in the sandbox
    {"map":  {"1.250,75": "1250.75"}}   the values seen, one by one

Whatever the spec, the result is only used where it is safe (``convert``):

* only values the engine cannot read are given to the rule;
* a result is kept only if it is a plain number whose digits are exactly the
  original digits (leading zeros aside) - so a rule can reformat a number but
  never invent, drop or scale one ("1.5k" -> "1500" is refused);
* anything else leaves the value exactly as it was.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal, Union

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app import codecheck

PLAIN_NUMBER = re.compile(r"-?\d+(\.\d+)?")
_ARABIC = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
_DIGIT_MAP = str.maketrans(_ARABIC + _PERSIAN, "0123456789" * 2)
MAX_OPS = 8


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Strip(_Op):
    """Remove spaces at both ends."""
    op: Literal["strip"]


class Remove(_Op):
    """Remove every occurrence of these characters (never digits)."""
    op: Literal["remove"]
    chars: str = Field(min_length=1, max_length=20)

    @field_validator("chars")
    @classmethod
    def _no_digits(cls, v):
        if any(ch.isdigit() for ch in v):
            raise ValueError("digits cannot be removed")
        return v


class Replace(_Op):
    """Replace literal text."""
    op: Literal["replace"]
    old: str = Field(min_length=1, max_length=10)
    new: str = Field(default="", max_length=10)


class RegexReplace(_Op):
    """Replace a pattern (Rust regex: linear time, no catastrophic backtracking)."""
    op: Literal["regex_replace"]
    pattern: str = Field(min_length=1, max_length=100)
    replacement: str = Field(default="", max_length=20)

    @model_validator(mode="after")
    def _compiles(self):
        if re.search(r"\$\{|\$[^\d]|\$$", self.replacement):
            raise ValueError("replacement may only refer to groups as $1 .. $9")
        try:
            pl.Series([""], dtype=pl.String).str.replace_all(self.pattern, self.replacement)
        except Exception as exc:  # noqa: BLE001 - any compile error
            raise ValueError(f"pattern does not compile: {exc}") from None
        return self


class ArabicDigits(_Op):
    """Arabic-Indic / Persian digits to 0-9; Arabic decimal ٫ to '.', ٬ removed."""
    op: Literal["arabic_digits"]


class DecimalComma(_Op):
    """'1.234,5' -> '1234.5' and '3,5' -> '3.5' (only values of exactly that shape)."""
    op: Literal["decimal_comma"]


Op = Annotated[Union[Strip, Remove, Replace, RegexReplace, ArabicDigits, DecimalComma],
               Field(discriminator="op")]


class NumberFormatSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ops: list[Op] | None = Field(default=None, min_length=1, max_length=MAX_OPS)
    code: str | None = Field(default=None, min_length=1, max_length=codecheck.MAX_CHARS)
    map: dict[str, str] | None = Field(default=None, min_length=1, max_length=2000)

    @model_validator(mode="after")
    def _exactly_one(self):
        given = [k for k in ("ops", "code", "map") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError("give exactly one of ops / code / map")
        if self.code is not None:
            problems = codecheck.check(self.code)
            if problems:
                raise ValueError("code: " + "; ".join(problems[:5]))
        if self.map is not None:
            for src, dst in self.map.items():
                if not src.strip() or len(src) > 80:
                    raise ValueError("map source values must be 1-80 characters")
                if not same_number(src, dst):
                    raise ValueError(f"{src!r} -> {dst!r} is not the same number")
        return self


def validate_format_spec(spec):
    """A normalized copy of a number_format spec, or ValueError with a short reason."""
    try:
        model = NumberFormatSpec.model_validate(spec)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise ValueError(f"{where + ': ' if where else ''}{first['msg']}") from None
    return model.model_dump(exclude_none=True)


# --------------------------------------------------------------------------- #
# integrity
# --------------------------------------------------------------------------- #
def _digits(text):
    return "".join(ch for ch in text.translate(_DIGIT_MAP) if ch.isdigit())


def digits_kept(before, after):
    """Are the digits of ``after`` exactly the digits of ``before``, in order?
    Only leading zeros may go ("0,5" -> "0.5").  So "1,50" may become "1.50" but
    not "1.5", and "1.000" may become "1000" but never "1" - a rule changes how a
    number is written, never which number it is."""
    return _digits(before).lstrip("0") == _digits(after).lstrip("0")


def is_plain_number(text):
    return isinstance(text, str) and bool(PLAIN_NUMBER.fullmatch(text.strip()))


_NEGATIVE = re.compile(r"^\s*[-−–]|^\s*\(.*\)\s*$")


def same_number(before, after):
    """``after`` is a plain number with ``before``'s digits and sign.  A value
    without a digit never becomes a number ("N/A" -> "0" is refused).  Where the
    decimal mark goes is the rule's judgement: that is what its tests check."""
    return (bool(_digits(before)) and is_plain_number(after) and digits_kept(before, after)
            and after.strip().startswith("-") == bool(_NEGATIVE.search(before)))


def guarded(before, after):
    """What a rule's output actually does to a value at run time."""
    if after is None or after == before:
        return before
    return after.strip() if same_number(before, after.strip()) else before


# --------------------------------------------------------------------------- #
# running a spec
# --------------------------------------------------------------------------- #
_DECIMAL_GROUPED = r"^\s*-?\d{1,3}(\.\d{3})+,\d+\s*$"
_DECIMAL_SIMPLE = r"^\s*-?\d+,\d+\s*$"


def _expr(op, v):
    kind = op["op"]
    if kind == "strip":
        return v.str.strip_chars()
    if kind == "remove":
        for ch in op["chars"]:
            v = v.str.replace_all(ch, "", literal=True)
        return v
    if kind == "replace":
        return v.str.replace_all(op["old"], op.get("new", ""), literal=True)
    if kind == "regex_replace":
        return v.str.replace_all(op["pattern"], op.get("replacement", ""))
    if kind == "arabic_digits":
        src = list(_ARABIC + _PERSIAN) + ["٫", "٬"]
        dst = list("0123456789" * 2) + [".", ""]
        return v.str.replace_many(src, dst)
    if kind == "decimal_comma":
        return (pl.when(v.str.contains(_DECIMAL_GROUPED))
                .then(v.str.replace_all(".", "", literal=True).str.replace(",", ".", literal=True))
                .when(v.str.contains(_DECIMAL_SIMPLE))
                .then(v.str.replace(",", ".", literal=True))
                .otherwise(v))
    raise ValueError(f"unknown operation {kind!r}")


def run_ops(values, ops):
    """Outputs of a declarative rule for a list of texts (trusted, vectorized)."""
    expr = pl.col("v")
    for op in ops:
        expr = _expr(op, expr)
    return (pl.DataFrame({"v": list(values)}, schema={"v": pl.String})
            .select(expr.alias("v"))["v"].to_list())


def raw_outputs(values, spec, *, seconds=10):
    """What the rule returns for each value - before any safety filter.
    ``(outputs, errors)``; code runs in the sandbox (may raise SandboxUnavailable)."""
    values = list(values)
    if "map" in spec:
        return [spec["map"].get(v, v) for v in values], {}
    if "ops" in spec:
        return run_ops(values, spec["ops"]), {}
    from app import sandbox

    return sandbox.run_code(spec["code"], values, seconds=seconds)


def convert(values, spec):
    """{value: plain number} for the values the rule turns into the SAME number;
    everything else is left out (and so left unchanged)."""
    outputs, _ = raw_outputs(values, spec)
    out = {}
    for before, after in zip(values, outputs):
        kept = guarded(before, after)
        if kept != before:
            out[before] = kept
    return out

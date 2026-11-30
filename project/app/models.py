"""The schema, as SQLAlchemy ORM models (the single description of every table).

Migrations (``migrations/versions``) are written out explicitly; a test checks
that migrating an empty database yields exactly these models, so the two
cannot drift apart.  Times are Unix seconds (float), as they always were.

Accounts            users -< sessions;  attempts (sign-in limits)
Rule library        rules -< versions;  rules -< shares
                    decisions, issues, served, answers (AI answers, persistent)
History / metrics   datasets -< runs -< rule_executions;  audit;  ai_requests
Cache invalidation  library_stamps (one counter per owner, bumped on every
                    rule change - the cached rule list is keyed by it)
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSON = sa.JSON().with_variant(JSONB(), "postgresql")
Time = sa.Float


class Base(DeclarativeBase):
    pass


# ----------------------------------------------------------------- accounts --
class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    username: Mapped[str] = mapped_column(sa.Text, unique=True)
    password: Mapped[str] = mapped_column(sa.Text)
    role: Mapped[str] = mapped_column(sa.Text, server_default="user")
    status: Mapped[str] = mapped_column(sa.Text, server_default="pending", index=True)
    created: Mapped[float] = mapped_column(Time)
    decided: Mapped[float | None] = mapped_column(Time)
    decided_by: Mapped[str | None] = mapped_column(sa.Text)
    last_login: Mapped[float | None] = mapped_column(Time)
    folder: Mapped[str | None] = mapped_column(sa.Text, unique=True)


class Session(Base):
    __tablename__ = "sessions"
    token: Mapped[str] = mapped_column(sa.Text, primary_key=True)    # SHA-256 of the cookie
    user_id: Mapped[int] = mapped_column(sa.ForeignKey("users.id", ondelete="CASCADE"), index=True)
    expires: Mapped[float] = mapped_column(Time)


class Attempt(Base):
    __tablename__ = "attempts"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    key: Mapped[str] = mapped_column(sa.Text)
    at: Mapped[float] = mapped_column(Time)
    __table_args__ = (sa.Index("attempts_key", "key", "at"),)


# ------------------------------------------------------------- rule library --
class Rule(Base):
    __tablename__ = "rules"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(sa.Text, server_default="")     # '' = shared library
    kind: Mapped[str] = mapped_column(sa.Text)
    scope: Mapped[str] = mapped_column(sa.Text)
    column_hint: Mapped[str | None] = mapped_column(sa.Text)
    active_version: Mapped[int | None] = mapped_column(sa.Integer)
    enabled: Mapped[int] = mapped_column(sa.Integer, server_default="1")
    successes: Mapped[int] = mapped_column(sa.Integer, server_default="0")
    failures: Mapped[int] = mapped_column(sa.Integer, server_default="0")
    corrections: Mapped[int] = mapped_column(sa.Integer, server_default="0")
    created: Mapped[float] = mapped_column(Time)
    quarantined: Mapped[int] = mapped_column(sa.Integer, server_default="0")
    last_used: Mapped[float | None] = mapped_column(Time)
    __table_args__ = (sa.UniqueConstraint("owner", "kind", "scope"),)   # no duplicate rules


class Version(Base):
    __tablename__ = "versions"
    rule_id: Mapped[int] = mapped_column(sa.ForeignKey("rules.id"), primary_key=True)
    version: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    status: Mapped[str] = mapped_column(sa.Text, index=True)   # candidate testing approved active deprecated rejected
    spec: Mapped[dict] = mapped_column(JSON)
    source: Mapped[str] = mapped_column(sa.Text)
    confidence: Mapped[float] = mapped_column(sa.Float)
    evidence: Mapped[dict] = mapped_column(JSON)
    created: Mapped[float] = mapped_column(Time)
    tests: Mapped[list | None] = mapped_column(JSON)
    applicability: Mapped[dict | None] = mapped_column(JSON)


class Decision(Base):
    __tablename__ = "decisions"
    owner: Mapped[str] = mapped_column(sa.Text, primary_key=True, server_default="")
    kind: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    scope: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    value: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    decision: Mapped[str] = mapped_column(sa.Text)
    updated: Mapped[float] = mapped_column(Time)


class Issue(Base):
    __tablename__ = "issues"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(sa.Text, server_default="")
    kind: Mapped[str] = mapped_column(sa.Text)
    scope: Mapped[str] = mapped_column(sa.Text)
    fingerprint: Mapped[str] = mapped_column(sa.Text)              # the problem signature
    payload: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(sa.Text, index=True)
    attempts: Mapped[int] = mapped_column(sa.Integer, server_default="0")
    error: Mapped[str | None] = mapped_column(sa.Text)
    updated: Mapped[float] = mapped_column(Time)
    __table_args__ = (sa.UniqueConstraint("owner", "fingerprint"),)


class Served(Base):
    __tablename__ = "served"
    owner: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    at: Mapped[float] = mapped_column(Time)


class Answer(Base):
    __tablename__ = "answers"
    question: Mapped[str] = mapped_column(sa.Text, primary_key=True)  # SHA-256 of model + prompt
    answer: Mapped[dict] = mapped_column(JSON)
    created: Mapped[float] = mapped_column(Time)


class Share(Base):
    __tablename__ = "shares"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    rule_id: Mapped[int] = mapped_column(sa.ForeignKey("rules.id"))
    version: Mapped[int] = mapped_column(sa.Integer)
    kind: Mapped[str] = mapped_column(sa.Text)
    scope: Mapped[str] = mapped_column(sa.Text)
    spec: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(sa.Text, server_default="pending")
    created: Mapped[float] = mapped_column(Time)
    decided: Mapped[float | None] = mapped_column(Time)
    __table_args__ = (sa.UniqueConstraint("rule_id", "version"),)


# ------------------------------------------------------- history / metrics --
class Dataset(Base):
    """An uploaded file: who owns it, where it is, its fingerprint - never its rows."""
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(sa.Text)
    stored_name: Mapped[str] = mapped_column(sa.Text)
    bytes: Mapped[int] = mapped_column(sa.BigInteger)
    fingerprint: Mapped[str] = mapped_column(sa.Text)              # SHA-256 of the file
    rows: Mapped[int | None] = mapped_column(sa.Integer)
    columns: Mapped[int | None] = mapped_column(sa.Integer)
    schema: Mapped[dict | None] = mapped_column(JSON)
    created: Mapped[float] = mapped_column(Time)
    last_used: Mapped[float | None] = mapped_column(Time)
    __table_args__ = (sa.UniqueConstraint("owner", "stored_name"),
                      sa.Index("datasets_fingerprint", "owner", "fingerprint"))


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(sa.Text, server_default="")
    created: Mapped[float] = mapped_column(Time)
    source: Mapped[str | None] = mapped_column(sa.Text)
    rows_before: Mapped[int | None] = mapped_column(sa.Integer)
    rows_after: Mapped[int | None] = mapped_column(sa.Integer)
    values_changed: Mapped[int | None] = mapped_column(sa.Integer)
    rules_applied: Mapped[int | None] = mapped_column(sa.Integer)
    cells_changed: Mapped[int | None] = mapped_column(sa.Integer)
    unknown_issues: Mapped[int | None] = mapped_column(sa.Integer)
    new_issues: Mapped[int | None] = mapped_column(sa.Integer)
    dataset_id: Mapped[int | None] = mapped_column(sa.ForeignKey("datasets.id", ondelete="SET NULL"))
    seconds: Mapped[float | None] = mapped_column(sa.Float)
    cached: Mapped[int] = mapped_column(sa.Integer, server_default="0")
    __table_args__ = (sa.Index("runs_owner", "owner", "id"),)


class RuleExecution(Base):
    __tablename__ = "rule_executions"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(sa.ForeignKey("runs.id", ondelete="CASCADE"))
    rule_id: Mapped[int] = mapped_column(sa.ForeignKey("rules.id", ondelete="CASCADE"), index=True)
    version: Mapped[int | None] = mapped_column(sa.Integer)
    column_name: Mapped[str | None] = mapped_column(sa.Text)
    cells: Mapped[int] = mapped_column(sa.Integer)
    created: Mapped[float] = mapped_column(Time)


class Audit(Base):
    __tablename__ = "audit"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(sa.Text, server_default="")
    created: Mapped[float] = mapped_column(Time)
    action: Mapped[str] = mapped_column(sa.Text)
    rule_id: Mapped[int | None] = mapped_column(sa.Integer)
    version: Mapped[int | None] = mapped_column(sa.Integer)
    detail: Mapped[dict | None] = mapped_column(JSON)
    __table_args__ = (sa.Index("audit_owner", "owner", "id"),)


class AIRequest(Base):
    __tablename__ = "ai_requests"
    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(sa.Text)
    kind: Mapped[str | None] = mapped_column(sa.Text)
    stage: Mapped[str | None] = mapped_column(sa.Text)
    model: Mapped[str | None] = mapped_column(sa.Text)
    seconds: Mapped[float] = mapped_column(sa.Float, server_default="0")
    cached: Mapped[int] = mapped_column(sa.Integer, server_default="0")    # 1 = answered from cache
    created: Mapped[float] = mapped_column(Time)
    __table_args__ = (sa.Index("ai_requests_owner", "owner", "id"),)


class LibraryStamp(Base):
    __tablename__ = "library_stamps"
    owner: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    stamp: Mapped[int] = mapped_column(sa.BigInteger, server_default="0")   # microseconds


# tables whose rows belong to one account (row-level security, PostgreSQL)
OWNED = ("rules", "decisions", "issues", "runs", "audit", "datasets", "ai_requests",
         "library_stamps", "served")

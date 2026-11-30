"""Baseline: the schema as it was before PostgreSQL (accounts + rule library).

Existing SQLite files are brought to this point by the old in-code upgrade
(``app.db.register_legacy_upgrade``) and then stamped, so nothing is recreated.

Revision ID: 0001
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(JSONB(), "postgresql")


def upgrade():
    op.create_table(
        "users",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("username", sa.Text, nullable=False, unique=True),
        sa.Column("password", sa.Text, nullable=False),
        sa.Column("role", sa.Text, nullable=False, server_default="user"),
        sa.Column("status", sa.Text, nullable=False, server_default="pending"),
        sa.Column("created", sa.Float, nullable=False),
        sa.Column("decided", sa.Float), sa.Column("decided_by", sa.Text),
        sa.Column("last_login", sa.Float), sa.Column("folder", sa.Text, unique=True))
    op.create_index("ix_users_status", "users", ["status"])
    op.create_table(
        "sessions",
        sa.Column("token", sa.Text, primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires", sa.Float, nullable=False))
    op.create_index("ix_sessions_user_id", "sessions", ["user_id"])
    op.create_table(
        "attempts",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("key", sa.Text, nullable=False), sa.Column("at", sa.Float, nullable=False))
    op.create_index("attempts_key", "attempts", ["key", "at"])

    op.create_table(
        "rules",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("owner", sa.Text, nullable=False, server_default=""),
        sa.Column("kind", sa.Text, nullable=False), sa.Column("scope", sa.Text, nullable=False),
        sa.Column("column_hint", sa.Text), sa.Column("active_version", sa.Integer),
        sa.Column("enabled", sa.Integer, nullable=False, server_default="1"),
        sa.Column("successes", sa.Integer, nullable=False, server_default="0"),
        sa.Column("failures", sa.Integer, nullable=False, server_default="0"),
        sa.Column("corrections", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created", sa.Float, nullable=False),
        sa.Column("quarantined", sa.Integer, nullable=False, server_default="0"),
        sa.Column("last_used", sa.Float),
        sa.UniqueConstraint("owner", "kind", "scope"))
    op.create_table(
        "versions",
        sa.Column("rule_id", sa.Integer, sa.ForeignKey("rules.id"), primary_key=True),
        sa.Column("version", sa.Integer, primary_key=True),
        sa.Column("status", sa.Text, nullable=False), sa.Column("spec", JSON, nullable=False),
        sa.Column("source", sa.Text, nullable=False), sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("evidence", JSON, nullable=False), sa.Column("created", sa.Float, nullable=False),
        sa.Column("tests", JSON), sa.Column("applicability", JSON))
    op.create_index("ix_versions_status", "versions", ["status"])
    op.create_table(
        "decisions",
        sa.Column("owner", sa.Text, primary_key=True, server_default=""),
        sa.Column("kind", sa.Text, primary_key=True), sa.Column("scope", sa.Text, primary_key=True),
        sa.Column("value", sa.Text, primary_key=True),
        sa.Column("decision", sa.Text, nullable=False), sa.Column("updated", sa.Float, nullable=False))
    op.create_table(
        "issues",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("owner", sa.Text, nullable=False, server_default=""),
        sa.Column("kind", sa.Text, nullable=False), sa.Column("scope", sa.Text, nullable=False),
        sa.Column("fingerprint", sa.Text, nullable=False), sa.Column("payload", JSON, nullable=False),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("attempts", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error", sa.Text), sa.Column("updated", sa.Float, nullable=False),
        sa.UniqueConstraint("owner", "fingerprint"))
    op.create_index("ix_issues_status", "issues", ["status"])
    op.create_table("served", sa.Column("owner", sa.Text, primary_key=True),
                    sa.Column("at", sa.Float, nullable=False))
    op.create_table(
        "runs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("owner", sa.Text, nullable=False, server_default=""),
        sa.Column("created", sa.Float, nullable=False), sa.Column("source", sa.Text),
        *[sa.Column(c, sa.Integer) for c in ("rows_before", "rows_after", "values_changed",
                                             "rules_applied", "cells_changed", "unknown_issues",
                                             "new_issues")])
    op.create_index("runs_owner", "runs", ["owner", "id"])
    op.create_table(
        "audit",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("owner", sa.Text, nullable=False, server_default=""),
        sa.Column("created", sa.Float, nullable=False), sa.Column("action", sa.Text, nullable=False),
        sa.Column("rule_id", sa.Integer), sa.Column("version", sa.Integer), sa.Column("detail", JSON))
    op.create_index("audit_owner", "audit", ["owner", "id"])
    op.create_table("answers", sa.Column("question", sa.Text, primary_key=True),
                    sa.Column("answer", JSON, nullable=False),
                    sa.Column("created", sa.Float, nullable=False))
    op.create_table(
        "shares",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("rule_id", sa.Integer, sa.ForeignKey("rules.id"), nullable=False),
        sa.Column("version", sa.Integer, nullable=False), sa.Column("kind", sa.Text, nullable=False),
        sa.Column("scope", sa.Text, nullable=False), sa.Column("spec", JSON, nullable=False),
        sa.Column("status", sa.Text, nullable=False, server_default="pending"),
        sa.Column("created", sa.Float, nullable=False), sa.Column("decided", sa.Float),
        sa.UniqueConstraint("rule_id", "version"))


def downgrade():
    for table in ("shares", "answers", "audit", "runs", "served", "issues", "decisions",
                  "versions", "rules", "attempts", "sessions", "users"):
        op.drop_table(table)

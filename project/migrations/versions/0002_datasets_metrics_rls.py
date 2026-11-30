"""Datasets, rule executions, AI requests, cache stamps; run metrics; row-level security.

Row-level security (PostgreSQL only).  The app connects as a role that does
not own the tables, so these policies apply to it; every transaction says whose
data it is about with ``set_config('app.owner', ...)`` (``app.db.transaction``):

* read:  your own rows and the shared library (owner = '');
* write: only your own rows; '*' is the system (learner, administrator).
* an unset owner matches nothing: a connection that forgot to say who it is
  for sees no account's rows at all.
Versions, shares and rule executions follow the rule they belong to.

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(JSONB(), "postgresql")
OWNED = ("rules", "decisions", "issues", "runs", "audit", "datasets", "ai_requests",
         "library_stamps", "served")
BY_RULE = ("versions", "shares", "rule_executions")
# after a transaction that set it, an unset owner reads as '' - the shared
# library's own owner value - so '' must count as nobody, never as a match
_WHO = "NULLIF(current_setting('app.owner', true), '')"
_ME = f"{_WHO} IN (owner, '*')"


def upgrade():
    op.create_table(
        "datasets",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("owner", sa.Text, nullable=False), sa.Column("stored_name", sa.Text, nullable=False),
        sa.Column("bytes", sa.BigInteger, nullable=False),
        sa.Column("fingerprint", sa.Text, nullable=False),
        sa.Column("rows", sa.Integer), sa.Column("columns", sa.Integer), sa.Column("schema", JSON),
        sa.Column("created", sa.Float, nullable=False), sa.Column("last_used", sa.Float),
        sa.UniqueConstraint("owner", "stored_name"))
    op.create_index("datasets_fingerprint", "datasets", ["owner", "fingerprint"])
    with op.batch_alter_table("runs") as runs:
        runs.add_column(sa.Column("dataset_id", sa.Integer,
                                  sa.ForeignKey("datasets.id", name="runs_dataset_id_fkey",
                                                ondelete="SET NULL")))
        runs.add_column(sa.Column("seconds", sa.Float))
        runs.add_column(sa.Column("cached", sa.Integer, nullable=False, server_default="0"))
    op.create_table(
        "rule_executions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("run_id", sa.Integer, sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("rule_id", sa.Integer, sa.ForeignKey("rules.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version", sa.Integer), sa.Column("column_name", sa.Text),
        sa.Column("cells", sa.Integer, nullable=False), sa.Column("created", sa.Float, nullable=False))
    op.create_index("ix_rule_executions_rule_id", "rule_executions", ["rule_id"])
    op.create_table(
        "ai_requests",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("owner", sa.Text, nullable=False), sa.Column("kind", sa.Text),
        sa.Column("stage", sa.Text), sa.Column("model", sa.Text),
        sa.Column("seconds", sa.Float, nullable=False, server_default="0"),
        sa.Column("cached", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created", sa.Float, nullable=False))
    op.create_index("ai_requests_owner", "ai_requests", ["owner", "id"])
    op.create_table("library_stamps", sa.Column("owner", sa.Text, primary_key=True),
                    sa.Column("stamp", sa.Integer, nullable=False, server_default="0"))

    if op.get_bind().dialect.name != "postgresql":
        return
    for table in OWNED:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY owner_read ON {table} FOR SELECT USING (owner = '' OR {_ME})")
        op.execute(f"CREATE POLICY owner_write ON {table} FOR ALL USING ({_ME}) WITH CHECK ({_ME})")
    for table in BY_RULE:
        rule = f"EXISTS (SELECT 1 FROM rules r WHERE r.id = {table}.rule_id"
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY rule_read ON {table} FOR SELECT USING ({rule}))")
        op.execute(f"CREATE POLICY rule_write ON {table} FOR ALL USING ({rule} AND "
                   f"{_WHO} IN (r.owner, '*'))) WITH CHECK ({rule} AND {_WHO} IN (r.owner, '*')))")


def downgrade():
    if op.get_bind().dialect.name == "postgresql":
        for table in OWNED:
            op.execute(f"DROP POLICY IF EXISTS owner_read ON {table}")
            op.execute(f"DROP POLICY IF EXISTS owner_write ON {table}")
            op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
        for table in BY_RULE:
            if table == "rule_executions":
                continue
            op.execute(f"DROP POLICY IF EXISTS rule_read ON {table}")
            op.execute(f"DROP POLICY IF EXISTS rule_write ON {table}")
            op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.drop_table("library_stamps")
    op.drop_table("ai_requests")
    op.drop_table("rule_executions")
    with op.batch_alter_table("runs") as runs:
        runs.drop_constraint("runs_dataset_id_fkey", type_="foreignkey")
        runs.drop_column("cached")
        runs.drop_column("seconds")
        runs.drop_column("dataset_id")
    op.drop_table("datasets")

"""Library stamps hold microsecond timestamps (never repeat after a reset or a
restore, so a cached rule list from another database state is never served).

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("library_stamps") as t:
        t.alter_column("stamp", type_=sa.BigInteger, existing_type=sa.Integer,
                       existing_nullable=False, existing_server_default="0")


def downgrade():
    op.execute("UPDATE library_stamps SET stamp = 0")
    with op.batch_alter_table("library_stamps") as t:
        t.alter_column("stamp", type_=sa.Integer, existing_type=sa.BigInteger,
                       existing_nullable=False, existing_server_default="0")

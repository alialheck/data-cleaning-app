"""Alembic environment: the connection comes from app.migrate_runner (or, from the
command line, from DATABASE_URL / RULES_DB)."""
from alembic import context

from app.models import Base

connection = context.config.attributes.get("connection")


def run(conn):
    context.configure(connection=conn, target_metadata=Base.metadata,
                      render_as_batch=conn.dialect.name == "sqlite",
                      compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


if connection is not None:
    run(connection)
else:
    import sqlalchemy as sa

    from app.db import url

    with sa.create_engine(url("rules")).connect() as conn:
        run(conn)
        conn.commit()

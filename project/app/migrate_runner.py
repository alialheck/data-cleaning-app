"""Alembic, driven from code (no alembic.ini): upgrade, stamp, downgrade, check."""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from app.db import MIGRATIONS


def _config(connection=None) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    cfg.attributes["connection"] = connection
    return cfg


def upgrade(connection, target: str = "head") -> None:
    command.upgrade(_config(connection), target)


def downgrade(connection, target: str) -> None:
    command.downgrade(_config(connection), target)


def stamp(connection, revision: str) -> None:
    command.stamp(_config(connection), revision)


def current(connection) -> str | None:
    return MigrationContext.configure(connection).get_current_revision()


def head() -> str:
    return ScriptDirectory.from_config(_config()).get_current_head()

#!/bin/sh
# Runs once, when the database volume is new.  Two roles besides the superuser:
#   cleaner_owner  owns the database and its tables; used only by migrations
#   cleaner_app    the app: reads and writes rows, cannot change the schema, and
#                  (not owning the tables) is subject to row-level security
set -eu
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v owner_pw="$OWNER_DB_PASSWORD" -v app_pw="$APP_DB_PASSWORD" <<'SQL'
CREATE ROLE cleaner_owner LOGIN PASSWORD :'owner_pw' NOSUPERUSER NOCREATEDB NOCREATEROLE;
CREATE ROLE cleaner_app   LOGIN PASSWORD :'app_pw'   NOSUPERUSER NOCREATEDB NOCREATEROLE;
SELECT format('ALTER DATABASE %I OWNER TO cleaner_owner', current_database()) \gexec
ALTER SCHEMA public OWNER TO cleaner_owner;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO cleaner_app;
SQL

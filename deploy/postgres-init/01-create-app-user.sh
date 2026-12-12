#!/bin/sh
set -eu

: "${APP_DB_USER:?APP_DB_USER is required}"
: "${APP_DB_PASSWORD:?APP_DB_PASSWORD is required}"

psql \
  --set=ON_ERROR_STOP=1 \
  --username "$POSTGRES_USER" \
  --dbname "$POSTGRES_DB" <<'SQL'
\getenv app_db_user APP_DB_USER
\getenv app_db_password APP_DB_PASSWORD
\getenv app_db_name POSTGRES_DB
CREATE ROLE :"app_db_user" LOGIN PASSWORD :'app_db_password';
ALTER DATABASE :"app_db_name" OWNER TO :"app_db_user";
GRANT ALL ON SCHEMA public TO :"app_db_user";
SQL

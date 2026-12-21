#!/bin/sh
set -eu

socket=/run/mysqld/mysqld.sock
mkdir -p /run/mysqld
chown mysql:mysql /run/mysqld /var/lib/mysql

if [ ! -d /var/lib/mysql/mysql ]; then
    mariadb-install-db --user=mysql --datadir=/var/lib/mysql --skip-test-db
fi

mariadbd \
    --user=mysql \
    --datadir=/var/lib/mysql \
    --bind-address=127.0.0.1 \
    --socket="$socket" \
    --pid-file=/run/mysqld/mysqld.pid \
    --skip-log-error &
mysql_pid=$!

attempt=0
until mariadb-admin --protocol=socket --socket="$socket" --user=root ping --silent >/dev/null 2>&1; do
    if ! kill -0 "$mysql_pid" 2>/dev/null; then
        echo "MariaDB exited before becoming ready." >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 60 ]; then
        echo "Timed out waiting for MariaDB." >&2
        exit 1
    fi
    sleep 1
done

export MYSQL_HOST=127.0.0.1
export MYSQL_PORT=3306
export MYSQL_USER=careerai_demo
export MYSQL_DATABASE=careerai_db
export MYSQL_PASSWORD
MYSQL_PASSWORD=$(python -c "import secrets; print(secrets.token_hex(24))")

mariadb --protocol=socket --socket="$socket" --user=root <<SQL
CREATE DATABASE IF NOT EXISTS \`careerai_db\`;
CREATE USER IF NOT EXISTS 'careerai_demo'@'127.0.0.1' IDENTIFIED BY '${MYSQL_PASSWORD}';
GRANT ALL PRIVILEGES ON \`careerai_db\`.* TO 'careerai_demo'@'127.0.0.1';
FLUSH PRIVILEGES;
SQL

python scripts/init_database.py --setup

gunicorn app:app --bind "0.0.0.0:${PORT:-10000}" --workers 1 --timeout 120 &
app_pid=$!

shutdown() {
    kill "$app_pid" "$mysql_pid" 2>/dev/null || true
    wait "$app_pid" "$mysql_pid" 2>/dev/null || true
}
trap shutdown INT TERM

wait "$app_pid"

#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-}"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

case "$TARGET" in
  ci-light)
    "$UV" run ruff check src tests
    "$UV" run pytest
    ;;
  ci-heavy)
    "$UV" run ruff check src tests

    tmp="$(mktemp -d)"
    ci_net=""
    ci_pg=""
    ci_flw=""
    cleanup() {
      rm -rf "$tmp"
      [ -n "$ci_flw" ] && docker rm -f "$ci_flw" >/dev/null 2>&1 || true
      [ -n "$ci_pg" ] && docker rm -f "$ci_pg" >/dev/null 2>&1 || true
      [ -n "$ci_net" ] && docker network rm "$ci_net" >/dev/null 2>&1 || true
    }
    trap cleanup EXIT INT TERM

    if command -v docker >/dev/null 2>&1 && { [ -z "${DATABASE_URL:-}" ] || [ -z "${FLOWABLE_URL:-}" ]; }; then
      ci_net="hackathon-ci-net-$$"
      ci_pg="hackathon-ci-pg-$$"
      ci_flw="hackathon-ci-flowable-$$"
      ci_pg_user="hackathon"
      ci_pg_db="hackathon"
      ci_pg_pass="ci-pg-$$-$(date +%s)"
      ci_flw_user="rest-admin"
      ci_flw_pass="ci-flw-$$-$(date +%s)"

      docker network create "$ci_net" >/dev/null
      docker run -d --name "$ci_pg" \
        --network "$ci_net" \
        -p 127.0.0.1::5432 \
        -e "POSTGRES_DB=$ci_pg_db" \
        -e "POSTGRES_USER=$ci_pg_user" \
        -e "POSTGRES_PASSWORD=$ci_pg_pass" \
        -v "$(pwd)/docker/postgres-init:/docker-entrypoint-initdb.d:ro" \
        postgres:17-alpine \
        postgres -c shared_buffers=128MB -c work_mem=8MB -c max_connections=60 >/dev/null

      # Probe TCP (-h 127.0.0.1) so pg_isready waits until initdb's temp Unix-socket
      # server has finished /docker-entrypoint-initdb.d/* and the real server is up.
      pg_ready=0
      for _ in $(seq 1 30); do
        if docker exec "$ci_pg" pg_isready -h 127.0.0.1 -U "$ci_pg_user" -d "$ci_pg_db" >/dev/null 2>&1; then
          pg_ready=1
          break
        fi
        sleep 1
      done
      if [ "$pg_ready" -ne 1 ]; then
        echo "PostgreSQL 17 failed to become ready on TCP 127.0.0.1:5432 within 30s" >&2
        docker logs --tail 50 "$ci_pg" >&2 || true
        exit 1
      fi

      pg_port="$(docker port "$ci_pg" 5432/tcp | head -n1 | awk -F: '{print $NF}')"
      export DATABASE_URL="postgresql://${ci_pg_user}:${ci_pg_pass}@127.0.0.1:${pg_port}/${ci_pg_db}"

      # Bind ephemeral Flowable on loopback-only host port so host-side pytest callback
      # servers are reachable regardless of host bridge firewall rules.
      flw_port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
      docker run -d --name "$ci_flw" \
        --network host \
        -e "SERVER_ADDRESS=127.0.0.1" \
        -e "SERVER_PORT=${flw_port}" \
        -e "SPRING_DATASOURCE_DRIVER_CLASS_NAME=org.postgresql.Driver" \
        -e "SPRING_DATASOURCE_URL=jdbc:postgresql://127.0.0.1:${pg_port}/${ci_pg_db}?currentSchema=flowable" \
        -e "SPRING_DATASOURCE_USERNAME=${ci_pg_user}" \
        -e "SPRING_DATASOURCE_PASSWORD=${ci_pg_pass}" \
        -e "SPRING_DATASOURCE_HIKARI_MINIMUM_IDLE=2" \
        -e "SPRING_DATASOURCE_HIKARI_MAXIMUM_POOL_SIZE=15" \
        -e "FLOWABLE_REST_APP_ADMIN_USER_ID=${ci_flw_user}" \
        -e "FLOWABLE_REST_APP_ADMIN_PASSWORD=${ci_flw_pass}" \
        -e "FLOWABLE_REST_APP_CREATE_DEMO_DEFINITIONS=false" \
        -e "JAVA_OPTS=-Xms256m -Xmx512m" \
        flowable/flowable-rest:7.1.0 >/dev/null

      flw_ready=0
      for _ in $(seq 1 90); do
        if docker exec "$ci_flw" sh -c "wget -T 3 -qO- --header=\"Authorization: Basic \$(printf '%s:%s' \"\$FLOWABLE_REST_APP_ADMIN_USER_ID\" \"\$FLOWABLE_REST_APP_ADMIN_PASSWORD\" | base64 | tr -d '\\n')\" http://127.0.0.1:${flw_port}/flowable-rest/actuator/health >/dev/null 2>&1"; then
          flw_ready=1
          break
        fi
        sleep 1
      done
      if [ "$flw_ready" -ne 1 ]; then
        echo "Flowable 7.1.0 failed to become healthy within 90s" >&2
        docker logs --tail 50 "$ci_flw" >&2 || true
        exit 1
      fi

      export FLOWABLE_URL="http://127.0.0.1:${flw_port}/flowable-rest"
      export FLOWABLE_USER="$ci_flw_user"
      export FLOWABLE_PASS="$ci_flw_pass"
      export FLOWABLE_PASSWORD="$ci_flw_pass"
      export FLOWABLE_CALLBACK_HOST="127.0.0.1"
    fi

    "$UV" run pytest

    for sc in baseline recession-stress affluent-fx-skew prod-dirty-noise abrupt-drift fraud-wave; do
      python3 src/hackathon/synth/generate.py \
        --customers 250 --months 12 --end 2026-11 --seed 2026 \
        --scenario "$sc" --out "$tmp/$sc" --truth-out "$tmp/${sc}_truth.csv"
    done
    "$UV" run python -c "
from pathlib import Path
from hackathon.contract import load_dataset
base = Path('$tmp')
for sc in ('baseline','recession-stress','affluent-fx-skew','prod-dirty-noise','abrupt-drift','fraud-wave'):
    b = load_dataset(base / sc)
    assert b.diagnostics.statement_math_ok_rate == 1.0, sc
    print(sc, b.diagnostics.row_counts['cleared_transactions.csv'], 'txns OK')
"
    ;;
  ci-nightly)
    bash ci/contract.sh ci-heavy
    "$UV" run python -m hackathon.eval.benchmark
    ;;
  *)
    echo "usage: bash ci/contract.sh ci-light|ci-heavy|ci-nightly" >&2
    exit 2
    ;;
esac

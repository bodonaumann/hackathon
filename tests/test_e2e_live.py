"""Issue #10: Deployment hardening checks & full live E2E smoke tests (memory, PG17, Flowable 7.1)."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import re
import socket
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
import uvicorn

from hackathon.contract import load_dataset
from hackathon.contract.schema import (
    EXPECTED_TABLES,
    STATEMENT_MONEY_COLS,
    TXN_ROLE_MAP,
    TXN_SEMANTIC_MAP,
)
from hackathon.live_contracts import ALLOWED_FRAUD_SIGNATURES, TxnEvent
from hackathon.model import CustomerClassifier
from hackathon.server import LiveRuntime, ServerConfig, create_app
from hackathon.store import EventStore, InMemoryEventStore, PostgresStore
from hackathon.stream.fraud import FraudSignatureDetector
from hackathon.stream.generator import (
    MCC_TO_GROUP,
    STRESS_MCCS,
    STRESS_TXN_CODES,
    LiveEventGenerator,
    _parse_synth_ts_ms,
)
from hackathon.synth.generate import ECOM_MCCS, HARD_NEGATIVE_TYPES, generate_dataset
from hackathon.workflow import FlowableClient

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_DIR = REPO_ROOT / "docker"

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
FLOWABLE_URL = os.environ.get("FLOWABLE_URL", "").strip()

INGEST_SECRET = "e2e-ingest-token-7788"
ADMIN_SECRET = "e2e-admin-token-3344"
BPMN_SECRET = "e2e-bpmn-token-9900"


# ---------------------------------------------------------------------------
# Helpers: lightweight stdlib Nginx & Compose block extractors (no PyYAML)
# ---------------------------------------------------------------------------


def _extract_nginx_locations(conf_text: str) -> dict[str, str]:
    """Extract top-level `location <expr> { ... }` blocks from nginx server config."""
    locations: dict[str, str] = {}
    pattern = re.compile(r"location\s+([^{]+?)\s*\{")
    pos = 0
    while True:
        match = pattern.search(conf_text, pos)
        if not match:
            break
        key = " ".join(match.group(1).split())
        depth = 1
        idx = match.end()
        while idx < len(conf_text) and depth > 0:
            ch = conf_text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        locations[key] = conf_text[match.end() : idx - 1]
        pos = idx
    return locations


def _extract_yaml_top_section(yaml_text: str, section: str) -> str:
    lines = yaml_text.splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        if re.match(rf"^{re.escape(section)}:\s*(#.*)?$", line):
            start = i + 1
            break
    if start is None:
        return ""
    out: list[str] = []
    for line in lines[start:]:
        if line and not line[0].isspace() and not line.lstrip().startswith("#"):
            break
        out.append(line)
    return "\n".join(out)


def _extract_compose_services(yaml_text: str) -> dict[str, str]:
    services_block = _extract_yaml_top_section(yaml_text, "services")
    services: dict[str, list[str]] = {}
    current: str | None = None
    for line in services_block.splitlines():
        m = re.match(r"^  ([a-zA-Z0-9_-]+):\s*(#.*)?$", line)
        if m:
            current = m.group(1)
            services[current] = []
        elif current is not None:
            services[current].append(line)
    return {k: "\n".join(v) for k, v in services.items()}


def _extract_service_networks(service_yaml: str) -> list[str]:
    lines = service_yaml.splitlines()
    nets: list[str] = []
    in_nets = False
    for line in lines:
        if re.match(r"^    networks:\s*$", line):
            in_nets = True
            continue
        if in_nets:
            if line.strip() == "" or line.lstrip().startswith("#"):
                continue
            if not line.startswith("      "):
                break
            m = re.match(r"^\s*-\s*([a-zA-Z0-9_-]+)\s*$", line)
            if m:
                nets.append(m.group(1))
            else:
                m2 = re.match(r"^\s*([a-zA-Z0-9_-]+):\s*$", line)
                if m2:
                    nets.append(m2.group(1))
    return nets


# ---------------------------------------------------------------------------
# 1. Static Hardening & Security Config Tests (always run in ci-light)
# ---------------------------------------------------------------------------


def test_nginx_main_conf_real_ip_and_rate_limit_zones() -> None:
    main_conf = (DOCKER_DIR / "nginx-main.conf").read_text(encoding="utf-8")
    assert "set_real_ip_from 172.16.0.0/12;" in main_conf
    assert "set_real_ip_from 10.0.0.0/8;" in main_conf
    assert "real_ip_header X-Forwarded-For;" in main_conf
    assert "real_ip_recursive on;" in main_conf
    assert "limit_conn_zone $binary_remote_addr zone=sse_per_ip:10m;" in main_conf
    assert "limit_req_zone $binary_remote_addr zone=api_per_ip:10m rate=10r/s;" in main_conf
    assert "limit_req_zone $binary_remote_addr zone=ctrl_per_ip:10m rate=1r/s;" in main_conf


def test_nginx_conf_sse_proxy_security_and_header_inheritance() -> None:
    nginx_conf = (DOCKER_DIR / "nginx.conf").read_text(encoding="utf-8")
    locations = _extract_nginx_locations(nginx_conf)

    # Server-level strict CSP with connect-src 'self' & form-action 'none'
    csp_match = re.search(r'add_header\s+Content-Security-Policy\s+"([^"]+)"\s+always;', nginx_conf)
    assert csp_match is not None, "Missing server-level Content-Security-Policy"
    csp = csp_match.group(1)
    for directive in (
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline'",
        "style-src 'self' 'unsafe-inline'",
        "connect-src 'self'",
        "img-src 'self' data:",
        "object-src 'none'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "form-action 'none'",
    ):
        assert directive in csp, f"Missing CSP directive: {directive}"

    # No add_header inside any location block so server-level security headers are inherited
    for loc_name, loc_body in locations.items():
        assert "add_header" not in loc_body, (
            f"location {loc_name!r} defines add_header and would drop server security headers"
        )

    # Defense-in-depth block on /internal/
    assert "/internal/" in locations, "Missing location /internal/ block"
    assert "return 404;" in locations["/internal/"]

    # SSE stream location
    assert "= /api/stream" in locations, "Missing location = /api/stream block"
    sse_loc = locations["= /api/stream"]
    assert "limit_except GET" in sse_loc
    assert "limit_conn sse_per_ip 3;" in sse_loc
    assert "proxy_pass http://api:8000/api/stream;" in sse_loc
    assert "proxy_http_version 1.1;" in sse_loc
    assert 'proxy_set_header Connection "";' in sse_loc
    assert "proxy_set_header Host $host;" in sse_loc
    assert "proxy_buffering off;" in sse_loc
    assert "proxy_request_buffering off;" in sse_loc
    assert "proxy_cache off;" in sse_loc
    assert "gzip off;" in sse_loc
    assert "proxy_read_timeout 3600s;" in sse_loc

    # Control plane location
    assert "/api/control/" in locations, "Missing location /api/control/ block"
    ctrl_loc = locations["/api/control/"]
    assert "limit_except POST" in ctrl_loc
    assert "limit_req zone=ctrl_per_ip burst=3 nodelay;" in ctrl_loc
    assert "client_max_body_size 1k;" in ctrl_loc
    assert "proxy_pass http://api:8000;" in ctrl_loc
    assert "proxy_http_version 1.1;" in ctrl_loc
    assert "proxy_read_timeout 15s;" in ctrl_loc

    # General read-only API location
    assert "/api/" in locations, "Missing location /api/ block"
    api_loc = locations["/api/"]
    assert "limit_except GET HEAD" in api_loc
    assert "limit_req zone=api_per_ip burst=20 nodelay;" in api_loc
    assert "proxy_pass http://api:8000;" in api_loc
    assert "proxy_http_version 1.1;" in api_loc
    assert "proxy_read_timeout 15s;" in api_loc

    # Dedicated ForwardAuth subrequest location (unthrottled by ctrl_per_ip 1r/s)
    assert "= /api/auth/pgadmin-sso" in locations, "Missing location = /api/auth/pgadmin-sso block"
    sso_loc = locations["= /api/auth/pgadmin-sso"]
    assert "limit_except GET HEAD" in sso_loc
    assert "ctrl_per_ip" not in sso_loc
    assert "proxy_pass http://api:8000;" in sso_loc


def test_compose_hardening_isolation_and_zero_secrets() -> None:
    compose = (DOCKER_DIR / "docker-compose.dashboard.yml").read_text(encoding="utf-8")
    services = _extract_compose_services(compose)
    assert {"db", "flowable", "api", "web", "pgadmin"}.issubset(services.keys()), (
        f"Expected db, flowable, api, web, pgadmin services; got {sorted(services.keys())}"
    )

    # Networks: docker_discovery (external) + hackathon_internal (internal: true)
    networks_block = _extract_yaml_top_section(compose, "networks")
    assert "docker_discovery:" in networks_block
    assert "external: true" in networks_block
    assert "hackathon_internal:" in networks_block
    assert "internal: true" in networks_block

    # Volumes: hackathon_pgdata + hackathon_pgadmin named volumes
    volumes_block = _extract_yaml_top_section(compose, "volumes")
    assert "hackathon_pgdata:" in volumes_block
    assert "hackathon_pgadmin:" in volumes_block

    # Internal-only services: zero published ports, zero Traefik labels, hackathon_internal ONLY
    for svc_name in ("db", "flowable", "api"):
        svc = services[svc_name]
        assert "ports:" not in svc, f"{svc_name} must not publish host ports"
        assert "traefik." not in svc, f"{svc_name} must not have Traefik labels"
        assert _extract_service_networks(svc) == ["hackathon_internal"], (
            f"{svc_name} must connect ONLY to hackathon_internal"
        )
        assert "no-new-privileges:true" in svc
        assert "json-file" in svc
        assert 'max-size: "10m"' in svc
        assert 'max-file: "3"' in svc

    # db service specifics
    db_svc = services["db"]
    assert "postgres:17-alpine" in db_svc
    assert "./postgres-init:/docker-entrypoint-initdb.d:ro" in db_svc
    assert "hackathon_pgdata:/var/lib/postgresql/data" in db_svc
    assert "mem_limit: 512m" in db_svc
    assert 'cpus: "1.0"' in db_svc
    assert "shm_size: 128m" in db_svc
    assert "pids_limit: 128" in db_svc
    assert "shared_buffers=128MB" in db_svc
    assert "work_mem=8MB" in db_svc
    assert "max_connections=60" in db_svc
    assert "pg_isready -h 127.0.0.1" in db_svc
    assert "${POSTGRES_PASSWORD:?" in db_svc

    # flowable service specifics
    flw_svc = services["flowable"]
    assert "flowable/flowable-rest:7.1.0" in flw_svc
    assert "org.postgresql.Driver" in flw_svc
    assert "currentSchema=flowable" in flw_svc
    assert "FLOWABLE_REST_APP_ADMIN_USER_ID" in flw_svc
    assert "FLOWABLE_REST_APP_ADMIN_PASSWORD" in flw_svc
    assert "${FLOWABLE_PASSWORD:?" in flw_svc
    assert "${POSTGRES_PASSWORD:?" in flw_svc
    assert "-Xms256m -Xmx512m" in flw_svc
    assert "mem_limit: 768m" in flw_svc
    assert 'cpus: "1.0"' in flw_svc
    assert "pids_limit: 128" in flw_svc
    assert "service_healthy" in flw_svc
    assert "start_period: 45s" in flw_svc
    assert "/flowable-rest/" in flw_svc

    # api service specifics
    api_svc = services["api"]
    assert "Dockerfile.api" in api_svc
    assert 'user: "10001:10001"' in api_svc
    assert "read_only: true" in api_svc
    assert "cap_drop:" in api_svc
    assert "ALL" in api_svc
    assert "cap_add" not in api_svc
    assert "mem_limit: 512m" in api_svc
    assert 'cpus: "1.0"' in api_svc
    assert "pids_limit: 64" in api_svc
    assert "/tmp:size=32m,noexec,nosuid,nodev" in api_svc
    assert "volumes:" not in api_svc, "api must have zero writable local filesystem volumes"
    assert "http://flowable:8080/flowable-rest" in api_svc
    assert "http://api:8000" in api_svc
    assert "${INGEST_TOKEN:?" in api_svc
    assert "${INTERNAL_BPMN_TOKEN:?" in api_svc
    assert "urllib.request.urlopen('http://127.0.0.1:8000/api/health'" in api_svc

    # web service specifics (existing hardening preserved + dual network + Traefik flushinterval)
    web_svc = services["web"]
    assert "nginxinc/nginx-unprivileged:1.27-alpine" in web_svc
    assert "read_only: true" in web_svc
    assert "cap_drop:" in web_svc
    assert "cap_add" not in web_svc
    assert "no-new-privileges:true" in web_svc
    assert set(_extract_service_networks(web_svc)) == {"docker_discovery", "hackathon_internal"}
    assert "traefik.http.services.hackathon.loadbalancer.responseforwarding.flushinterval=100ms" in web_svc

    # pgadmin service specifics (Traefik TLS edge + internal DB access, preloaded server + pgpass, hardened)
    pga_svc = services["pgadmin"]
    assert "dpage/pgadmin4:9.20.0" in pga_svc
    assert "ports:" not in pga_svc, "pgadmin must not publish host ports"
    assert "no-new-privileges:true" in pga_svc
    assert "cap_drop:" in pga_svc
    assert "cap_add" not in pga_svc
    assert "mem_limit:" in pga_svc
    assert "pids_limit:" in pga_svc
    assert "hackathon_pgadmin:/var/lib/pgadmin" in pga_svc
    assert set(_extract_service_networks(pga_svc)) == {"docker_discovery", "hackathon_internal"}
    assert "Host(`pgadmin-hackathon.naumann.cloud`)" in pga_svc
    assert "traefik.http.routers.hackathon-pgadmin.middlewares=hackathon-pgadmin-sso" in pga_svc
    assert (
        "traefik.http.middlewares.hackathon-pgadmin-sso.forwardauth.address="
        "http://hackathon-web-1:8080/api/auth/pgadmin-sso"
    ) in pga_svc
    assert (
        "traefik.http.middlewares.hackathon-pgadmin-sso.forwardauth.authResponseHeaders="
        "X-Forwarded-User,X-Pgadmin-Webserver-Secret"
    ) in pga_svc
    assert "traefik.http.services.hackathon-pgadmin.loadbalancer.server.port=8080" in pga_svc
    assert "['webserver']" in pga_svc
    assert "./pgadmin-bootstrap.py:/pgadmin-bootstrap.py:ro" in pga_svc
    assert "/misc/ping" in pga_svc

    bootstrap_path = DOCKER_DIR / "pgadmin-bootstrap.py"
    assert bootstrap_path.is_file(), f"Missing {bootstrap_path}"
    bootstrap_src = bootstrap_path.read_text(encoding="utf-8")
    for token in (
        "add-external-user",
        "Hackathon PostgreSQL 17",
        '"Group": "Servers"',
        '"Host": "db"',
        '"PassFile": "/.pgpass"',
        "browser_tree_state",
        "Browser/Layout",
        "id-query-tool_",
        "application_state",
        "user_macros",
        "user_preferences",
        "01_operator_workbench.sql",
        "02_schema_ddl_templates.sql",
    ):
        assert token in bootstrap_src, f"pgadmin-bootstrap.py missing {token!r}"

    # Zero hardcoded passwords or tokens in YAML
    secret_env_re = re.compile(
        r"^\s*(?:-\s*)?([A-Z0-9_]*(?:PASSWORD|TOKEN|SECRET)[A-Z0-9_]*)\s*[:=]\s*(.+?)\s*$"
    )
    for line in compose.splitlines():
        m = secret_env_re.match(line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip().strip('"').strip("'")
        assert val.startswith("${") and val.endswith("}"), (
            f"Secret env {key} must be injected via ${{...}}, found literal {val!r}"
        )
        # Never embed a non-empty hardcoded default secret like :-changeme or :-test
        default_match = re.search(r":-(.+)\}$", val)
        assert default_match is None, f"Secret env {key} must not have a hardcoded default: {val!r}"


def test_pgadmin_bootstrap_fresh_volume_passes_distro_log_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import sqlite3
    import sys
    import types

    if "cryptography.fernet" not in sys.modules:
        crypto_mod = types.ModuleType("cryptography")
        fernet_mod = types.ModuleType("cryptography.fernet")

        class _StubFernet:
            def __init__(self, _key: bytes) -> None:
                pass

            def encrypt(self, payload: bytes) -> bytes:
                return payload

        fernet_mod.Fernet = _StubFernet  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cryptography", crypto_mod)
        monkeypatch.setitem(sys.modules, "cryptography.fernet", fernet_mod)

    spec = importlib.util.spec_from_file_location(
        "pgadmin_bootstrap_under_test", DOCKER_DIR / "pgadmin-bootstrap.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data_dir = tmp_path / "pgadmin_data"
    tmp_dir = tmp_path / "tmp"
    data_dir.mkdir()
    tmp_dir.mkdir()

    orig_path = mod.pathlib.Path

    def _redirect_path(raw: str | Path) -> Path:
        s = str(raw)
        if s.startswith("/var/lib/pgadmin"):
            suffix = s.removeprefix("/var/lib/pgadmin").lstrip("/")
            return orig_path(data_dir / suffix) if suffix else orig_path(data_dir)
        if s.startswith("/tmp/"):
            return orig_path(tmp_dir / s.removeprefix("/tmp/"))
        return orig_path(raw)

    monkeypatch.setattr(mod.pathlib, "Path", _redirect_path)
    monkeypatch.setattr(mod, "_query_postgres_oids", lambda *_a, **_kw: (16384, 2200))
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-pg-pass")
    monkeypatch.setenv("INTERNAL_BPMN_TOKEN", "test-bpmn-token")
    monkeypatch.setenv("PGADMIN_DEFAULT_EMAIL", "pgadmin-internal@naumann.cloud")
    monkeypatch.delenv("PGADMIN_DEFAULT_PASSWORD", raising=False)
    monkeypatch.delenv("CONFIG_DISTRO_FILE_PATH", raising=False)

    recorded_runs: list[tuple[list[str], dict[str, str]]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        env = dict(kwargs.get("env") or {})
        recorded_runs.append((list(cmd), env))
        if cmd[1].endswith("run_pgadmin.py"):
            with sqlite3.connect(str(data_dir / "pgadmin4.db")) as con:
                con.executescript(
                    """
                    CREATE TABLE keys (name TEXT PRIMARY KEY, value TEXT);
                    INSERT INTO keys VALUES ('SECRET_KEY', '0123456789abcdef0123456789abcdef');
                    CREATE TABLE user (id INTEGER PRIMARY KEY, username TEXT, auth_source TEXT);
                    CREATE TABLE servergroup (id INTEGER PRIMARY KEY, user_id INTEGER, name TEXT);
                    CREATE TABLE server (
                        id INTEGER PRIMARY KEY, user_id INTEGER, servergroup_id INTEGER,
                        name TEXT, host TEXT, maintenance_db TEXT, username TEXT
                    );
                    CREATE TABLE module_preference (id INTEGER PRIMARY KEY, name TEXT);
                    CREATE TABLE preference_category (id INTEGER PRIMARY KEY, mid INTEGER, name TEXT);
                    CREATE TABLE preferences (id INTEGER PRIMARY KEY, cid INTEGER, name TEXT);
                    CREATE TABLE user_preferences (pid INTEGER, uid INTEGER, value TEXT, PRIMARY KEY (pid, uid));
                    CREATE TABLE user_macros (id INTEGER PRIMARY KEY, mid INTEGER, uid INTEGER, name TEXT, sql TEXT);
                    CREATE TABLE setting (user_id INTEGER, setting TEXT, value TEXT);
                    CREATE TABLE application_state (uid INTEGER, id INTEGER, connection_info TEXT, tool_data TEXT);
                    """
                )
        elif len(cmd) >= 3 and cmd[2] == "add-external-user":
            uname = cmd[3]
            with sqlite3.connect(str(data_dir / "pgadmin4.db")) as con:
                cur = con.execute(
                    "INSERT INTO user (username, auth_source) VALUES (?, 'webserver')", (uname,)
                )
                con.execute(
                    "INSERT INTO servergroup (user_id, name) VALUES (?, 'Servers')",
                    (cur.lastrowid,),
                )
        elif len(cmd) >= 3 and cmd[2] == "load-servers":
            uname = cmd[cmd.index("--user") + 1]
            with sqlite3.connect(str(data_dir / "pgadmin4.db")) as con:
                urow = con.execute("SELECT id FROM user WHERE username = ?", (uname,)).fetchone()
                grow = con.execute(
                    "SELECT id FROM servergroup WHERE user_id = ? AND name = 'Servers'", (urow[0],)
                ).fetchone()
                con.execute(
                    "INSERT INTO server (user_id, servergroup_id, name, host, maintenance_db, username) "
                    "VALUES (?, ?, 'Hackathon PostgreSQL 17', 'db', 'hackathon', 'hackathon')",
                    (urow[0], grow[0]),
                )
        return types.SimpleNamespace(returncode=0)

    execv_calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        mod.os,
        "execv",
        lambda path, argv: execv_calls.append((path, list(argv), dict(os.environ))),
    )

    mod.main()

    assert len(recorded_runs) == 5, f"Expected 1 run_pgadmin + 4 setup.py calls, got {len(recorded_runs)}"
    for cmd, sub_env in recorded_runs:
        distro_path = sub_env.get("CONFIG_DISTRO_FILE_PATH", "")
        assert distro_path, f"Subprocess {cmd} missing CONFIG_DISTRO_FILE_PATH override"
        distro_text = orig_path(distro_path).read_text(encoding="utf-8")
        assert "LOG_FILE = '/dev/null'" in distro_text
        assert "CHECK_EMAIL_DELIVERABILITY = False" in distro_text

    assert len(execv_calls) == 1
    assert execv_calls[0][0] == "/entrypoint.sh"
    assert "CONFIG_DISTRO_FILE_PATH" not in execv_calls[0][2], (
        "Must not leak CONFIG_DISTRO_FILE_PATH into /entrypoint.sh os.environ"
    )



def test_postgres_init_sql_and_dockerfile_api_hardening() -> None:
    init_sql_path = DOCKER_DIR / "postgres-init" / "01-flowable-schema.sql"
    assert init_sql_path.is_file(), f"Missing {init_sql_path}"
    init_sql = init_sql_path.read_text(encoding="utf-8")
    assert "CREATE SCHEMA IF NOT EXISTS flowable;" in init_sql

    schema_sql_path = DOCKER_DIR / "postgres-init" / "02-hackathon-schema.sql"
    assert schema_sql_path.is_file(), f"Missing {schema_sql_path}"
    schema_sql = schema_sql_path.read_text(encoding="utf-8")
    for tbl in (
        "raw_events",
        "rollup_10s",
        "rollup_1m",
        "rollup_1h",
        "rollup_1d",
        "rollup_cycle",
        "account_live_state",
        "portfolio_snapshots",
        "alert_cases",
        "bpmn_runs",
        "fraud_surge_events",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {tbl} (" in schema_sql, f"Missing table {tbl} in {schema_sql_path}"
    for idx in (
        "idx_raw_ts_brin",
        "idx_raw_acct_ts",
        "idx_raw_fraud_ts",
        "idx_rollup_10s_dim",
        "idx_rollup_cycle_dim",
        "idx_snapshots_ts",
        "idx_alerts_ts",
        "idx_bpmn_ts",
        "idx_fraud_surge_ts",
    ):
        assert idx in schema_sql, f"Missing index {idx} in {schema_sql_path}"


def _extract_sql_table_columns(schema_sql: str, table_name: str) -> dict[str, str]:
    """Parse `CREATE TABLE IF NOT EXISTS <table> ( ... );` into ordered `{col: ddl_rest}`."""
    m = re.search(
        rf"CREATE TABLE IF NOT EXISTS {re.escape(table_name)}\s*\((.*?)\);",
        schema_sql,
        re.DOTALL,
    )
    assert m is not None, f"Missing CREATE TABLE IF NOT EXISTS {table_name} block"
    cols: dict[str, str] = {}
    for raw_line in m.group(1).splitlines():
        line = re.sub(r"--.*$", "", raw_line).strip().rstrip(",")
        if not line:
            continue
        first_tok = line.split()[0].upper()
        if first_tok in {"PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT"}:
            continue
        col_name, rest = line.split(None, 1)
        cols[col_name] = rest
    return cols


def test_postgres_canonical_7_table_csv_schema_and_chf_views() -> None:
    """02-hackathon-schema.sql must define all 7 canonical CSV tables, FKs, raw units, and CHF views."""
    schema_sql = (DOCKER_DIR / "postgres-init" / "02-hackathon-schema.sql").read_text(
        encoding="utf-8"
    )

    # 1. Exact column-name & order parity with EXPECTED_TABLES from the 7 CSVs
    for csv_name, expected_cols in EXPECTED_TABLES.items():
        tbl = csv_name.removesuffix(".csv")
        cols = _extract_sql_table_columns(schema_sql, tbl)
        assert tuple(cols.keys()) == expected_cols, (
            f"Column mismatch for {tbl}: expected {expected_cols}, got {tuple(cols.keys())}"
        )

    # 2. Monetary units: raw Rappen BIGINT on accounts.current_balance_amt & statements, CHF NUMERIC elsewhere
    accounts_cols = _extract_sql_table_columns(schema_sql, "accounts")
    assert accounts_cols["current_balance_amt"].startswith("BIGINT")
    for chf_col in ("credit_limit_amt", "cash_limit_amt", "highest_payment_amt"):
        assert accounts_cols[chf_col].startswith("NUMERIC")

    stmt_cols = _extract_sql_table_columns(schema_sql, "account_statements")
    for rappen_col in STATEMENT_MONEY_COLS:
        assert stmt_cols[rappen_col].startswith("BIGINT"), (
            f"account_statements.{rappen_col} must be BIGINT Rappen, got {stmt_cols[rappen_col]}"
        )

    cards_cols = _extract_sql_table_columns(schema_sql, "cards")
    for chf_col in (
        "spending_limit_amt",
        "cash_limit_amt",
        "available_amt",
        "transferable_credit_amt",
    ):
        assert cards_cols[chf_col].startswith("NUMERIC")

    txn_cols = _extract_sql_table_columns(schema_sql, "cleared_transactions")
    for chf_col in ("txn_amount", "posting_amount", "markup_amt"):
        assert txn_cols[chf_col].startswith("NUMERIC")

    # 3. Leading-zero-bearing identifiers & codes must stay TEXT (never INT/BIGINT)
    assert accounts_cols["account_type_code"].startswith("TEXT")
    assert stmt_cols["currency_code"].startswith("TEXT")
    for text_code in (
        "transaction_id",
        "txn_type_code",
        "txn_currency",
        "posting_currency",
        "mcc",
        "authorization_code",
        "merchant_id",
    ):
        assert txn_cols[text_code].startswith("TEXT"), (
            f"cleared_transactions.{text_code} must be TEXT, got {txn_cols[text_code]}"
        )

    # 4. Referential integrity FKs across the 7 CSV tables
    assert "REFERENCES customers (customer_id)" in accounts_cols["customer_id"]
    assert "REFERENCES accounts (account_id)" in cards_cols["account_id"]
    assert "REFERENCES customers (customer_id)" in cards_cols["customer_id"]
    assert "UNIQUE" in cards_cols["card_number_hash"]
    assert "REFERENCES accounts (account_id)" in stmt_cols["account_id"]
    assert "REFERENCES accounts (account_id)" in txn_cols["account_id"]
    assert "REFERENCES txn_type_codes (txn_type_code)" in txn_cols["txn_type_code"]
    assert "REFERENCES cards (card_number_hash)" in txn_cols["card_number_hash"]
    assert "REFERENCES merchant_categories (mcc)" in txn_cols["mcc"]

    # 5. CHF-normalized views over Rappen tables
    assert "CREATE OR REPLACE VIEW accounts_chf AS" in schema_sql
    assert "current_balance_chf" in schema_sql
    assert "CREATE OR REPLACE VIEW account_statements_chf AS" in schema_sql
    for col in (
        "opening_balance_chf",
        "total_debits_chf",
        "total_credits_chf",
        "closing_balance_chf",
        "closing_min_payment_chf",
        "credit_limit_chf",
        "statement_math_ok",
    ):
        assert col in schema_sql, f"Missing view column {col} in 02-hackathon-schema.sql"

    # 6. Tokenized wallet_id migration on cleared_transactions (Issue #24)
    assert "ALTER TABLE cleared_transactions ADD COLUMN IF NOT EXISTS wallet_id TEXT" in schema_sql
    assert "chk_cleared_transactions_wallet_id_hex16" in schema_sql
    assert "idx_cleared_txns_wallet_id" in schema_sql


def test_postgres_canonical_7_table_schema_live_load(tmp_path: Path) -> None:
    """When DATABASE_URL is set, apply 02-hackathon-schema.sql idempotently and load 7 synth CSVs."""
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL not set; skipping live PG17 7-table schema round-trip")

    schema_sql = (DOCKER_DIR / "postgres-init" / "02-hackathon-schema.sql").read_text(
        encoding="utf-8"
    )
    out_dir = tmp_path / "synth_pg_schema"
    generate_dataset(
        customers_n=12,
        months=3,
        end_ym="2026-11",
        seed=77,
        out_dir=out_dir,
        scenario="baseline",
    )

    temp_schema = f"test_csv_schema_{uuid.uuid4().hex[:10]}"
    load_order = (
        "merchant_categories",
        "txn_type_codes",
        "customers",
        "accounts",
        "cards",
        "account_statements",
        "cleared_transactions",
    )
    with psycopg.connect(DATABASE_URL, autocommit=False) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute(f"CREATE SCHEMA {temp_schema}")
                cur.execute(f"SET LOCAL search_path TO {temp_schema}")
                # Execute DDL twice to guarantee idempotency
                cur.execute(schema_sql)
                cur.execute(schema_sql)

                expected_counts: dict[str, int] = {}
                for tbl in load_order:
                    csv_path = out_dir / f"{tbl}.csv"
                    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                        reader = csv.DictReader(fh)
                        cols = list(reader.fieldnames or [])
                        rows = list(reader)
                    expected_counts[tbl] = len(rows)
                    placeholders = ", ".join(["%s"] * len(cols))
                    col_list = ", ".join(cols)
                    sql = f"INSERT INTO {tbl} ({col_list}) VALUES ({placeholders})"
                    converted: list[tuple[Any, ...]] = []
                    for r in rows:
                        vals: list[Any] = []
                        for c in cols:
                            v = r[c]
                            if v == "":
                                vals.append(None)
                            elif c == "txn_time":
                                vals.append(v.replace(".", ":"))
                            elif c in ("birth_date", "holder_birth_date"):
                                # Guard 2-digit birth year century (e.g. '83' -> 1983, '04' -> 2004)
                                dd, mon, yy = v.split("-")
                                yyyy = f"19{yy}" if int(yy) > 26 else f"20{yy}"
                                vals.append(f"{dd}-{mon}-{yyyy}")
                            else:
                                vals.append(v)
                        converted.append(tuple(vals))
                    if converted:
                        cur.executemany(sql, converted)

                for tbl, exp_n in expected_counts.items():
                    cur.execute(f"SELECT COUNT(*) FROM {tbl}")
                    got_n = cur.fetchone()[0]
                    assert got_n == exp_n, f"{tbl}: expected {exp_n}, got {got_n}"

                # Verify CHF views and double-entry statement math
                cur.execute(
                    "SELECT COUNT(*), SUM(CASE WHEN statement_math_ok THEN 1 ELSE 0 END) "
                    "FROM account_statements_chf"
                )
                total_s, ok_s = cur.fetchone()
                assert total_s == expected_counts["account_statements"]
                assert ok_s == total_s

                cur.execute(
                    "SELECT COUNT(*) FROM accounts_chf "
                    "WHERE current_balance_chf = ROUND(current_balance_amt / 100.0, 2)"
                )
                assert cur.fetchone()[0] == expected_counts["accounts"]
            conn.rollback()
        finally:
            conn.rollback()
            with conn.cursor() as cur:
                cur.execute(f"DROP SCHEMA IF EXISTS {temp_schema} CASCADE")
            conn.commit()

    dockerfile_path = DOCKER_DIR / "Dockerfile.api"
    assert dockerfile_path.is_file(), f"Missing {dockerfile_path}"
    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    assert "python:3.12-slim" in dockerfile
    assert "10001" in dockerfile
    assert re.search(r"^USER\s+10001:10001\b", dockerfile, re.MULTILINE)
    assert "workflows/portfolio_monitor.bpmn20.xml" in dockerfile or "workflows" in dockerfile
    assert "uvicorn" in dockerfile
    assert "hackathon.server.app:build_app_from_env" in dockerfile
    assert "--factory" in dockerfile
    # Cap BLAS/OpenMP thread pools so pids_limit=64 does not abort OpenBLAS on high-core hosts
    assert "OPENBLAS_NUM_THREADS=1" in dockerfile
    assert "OMP_NUM_THREADS=1" in dockerfile


def test_ci_contract_pg_isready_uses_tcp_loopback() -> None:
    """ci/contract.sh must probe PG17 via TCP (-h 127.0.0.1) so initdb's temp Unix socket
    never causes a premature readiness break and silent failure during server restart."""
    contract = (REPO_ROOT / "ci" / "contract.sh").read_text(encoding="utf-8")
    pg_isready_lines = [line for line in contract.splitlines() if "pg_isready" in line]
    assert pg_isready_lines, "ci/contract.sh must check PostgreSQL readiness with pg_isready"
    for line in pg_isready_lines:
        assert "-h 127.0.0.1" in line, f"pg_isready must target TCP loopback: {line!r}"
    assert "pg_ready" in contract


# ---------------------------------------------------------------------------
# 2. E2E Live Smoke Helpers (InMemoryEventStore + PostgreSQL 17)
# ---------------------------------------------------------------------------


def _make_pg_store() -> tuple[PostgresStore, str]:
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL not set; skipping PostgreSQL 17 E2E smoke test")
    schema = f"test_e2e_{uuid.uuid4().hex[:12]}"
    store = PostgresStore(DATABASE_URL, schema=schema)
    store.init_schema()
    return store, schema


def _drop_pg_schema(schema: str) -> None:
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@pytest.fixture(params=["memory", "postgres"])
def e2e_store(request: pytest.FixtureRequest) -> Iterator[EventStore]:
    if request.param == "memory":
        store = InMemoryEventStore()
        store.init_schema()
        yield store
        store.close()
        return

    pg_store, schema = _make_pg_store()
    try:
        yield pg_store
    finally:
        pg_store.close()
        _drop_pg_schema(schema)


@asynccontextmanager
async def _open_asgi_sse(
    app: Any,
    path: str,
    *,
    headers: dict[str, str] | None = None,
) -> AsyncIterator[tuple[int, dict[str, str], AsyncIterator[str]]]:
    """Open live ASGI SSE stream so background broadcasts yield chunks immediately."""
    path_only, _, query_str = path.partition("?")
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path_only,
        "raw_path": path_only.encode("ascii"),
        "query_string": query_str.encode("ascii"),
        "headers": raw_headers,
        "server": ("test", 80),
        "client": ("127.0.0.1", 54321),
    }

    started = asyncio.Event()
    disconnected = asyncio.Event()
    status_holder: list[int] = [0]
    headers_holder: dict[str, str] = {}
    chunk_q: asyncio.Queue[str | None] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        mtype = message["type"]
        if mtype == "http.response.start":
            status_holder[0] = int(message["status"])
            for hk, hv in message.get("headers", []):
                headers_holder[hk.decode("latin-1").lower()] = hv.decode("latin-1")
            started.set()
        elif mtype == "http.response.body":
            body = message.get("body", b"")
            if body:
                await chunk_q.put(body.decode("utf-8"))
            if not message.get("more_body", False):
                await chunk_q.put(None)

    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(started.wait(), timeout=3.0)

    async def line_iter() -> AsyncIterator[str]:
        buf = ""
        while True:
            chunk = await chunk_q.get()
            if chunk is None:
                if buf:
                    yield buf
                return
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                yield line.rstrip("\r")

    try:
        yield status_holder[0], headers_holder, line_iter()
    finally:
        disconnected.set()
        try:
            await asyncio.wait_for(task, timeout=1.5)
        except (TimeoutError, asyncio.CancelledError):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass


async def _read_sse_frame(line_iter: AsyncIterator[str], timeout: float = 5.0) -> dict[str, Any]:
    """Read the next non-comment SSE frame (`event`, `id`, `data`)."""
    event_name = "message"
    event_id: str | None = None
    data_lines: list[str] = []

    async def _next_line() -> str:
        return await asyncio.wait_for(anext(line_iter), timeout=timeout)

    while True:
        line = await _next_line()
        if line == "":
            if data_lines:
                raw_data = "\n".join(data_lines)
                return {
                    "event": event_name,
                    "id": event_id,
                    "data": json.loads(raw_data),
                }
            event_name = "message"
            event_id = None
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip()
        elif line.startswith("id:"):
            event_id = line[len("id:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())


async def _collect_until(
    line_iter: AsyncIterator[str],
    predicate: Any,
    *,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for SSE condition; received={frames!r}")
        frame = await _read_sse_frame(line_iter, timeout=remaining)
        frames.append(frame)
        if predicate(frames):
            return frames


# ---------------------------------------------------------------------------
# 2. Full End-to-End Live Smoke (runs on memory in ci-light AND PG17 in ci-heavy)
# ---------------------------------------------------------------------------


def test_e2e_backfill_live_bpmn_sse_zoom_and_handoff(e2e_store: EventStore) -> None:
    """Full pipeline: backfill -> live ingest -> fast scorer -> BPMN -> SSE resume -> 5-preset zoom -> live handoff."""

    async def _run() -> None:
        now_ms = int(time.time() * 1000)
        cfg = ServerConfig(
            ingest_token=INGEST_SECRET,
            admin_token=ADMIN_SECRET,
            internal_bpmn_token=BPMN_SECRET,
            demo_generator_enabled=False,
            monitor_interval_s=0.0,
            retention_interval_s=0.0,
            scorer_debounce_s=0.0,
            scorer_window_ms=86_400_000,
        )
        rt = LiveRuntime(config=cfg, store=e2e_store)
        app = create_app(rt)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Historical multi-month backfill via generator -> POST /api/ingest/events?broadcast=false
                gen = LiveEventGenerator(
                    seed=2026,
                    scenario="baseline",
                    accounts=24,
                    start_ts_ms=now_ms - 6 * 3_600_000,
                )
                backfill_events = [
                    ev
                    for batch in gen.generate_backfill(
                        months=12,
                        accounts=24,
                        end_ts_ms=now_ms - 120_000,
                    )
                    for ev in batch
                ]
                assert len(backfill_events) >= 100

                # Also seed recent historical points spanning 6h and 15m so all 5 zoom presets are populated
                span_seed_events: list[TxnEvent] = []
                for offset_ms in (6 * 3_600_000 - 60_000, 3_600_000, 10 * 60_000, 3 * 60_000):
                    span_seed_events.extend(gen.next_batch(count=3, now_ms=now_ms - offset_ms))

                all_backfill = backfill_events + span_seed_events
                for i in range(0, len(all_backfill), 2000):
                    chunk = [ev.to_dict() for ev in all_backfill[i : i + 2000]]
                    r = await client.post(
                        "/api/ingest/events?broadcast=false",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": chunk},
                    )
                    assert r.status_code == 200, r.text
                    body = r.json()
                    assert body["accepted"] == len(chunk)
                    assert body["deduped"] == 0

                # 2. Open live SSE stream, verify hello, then ingest live generator ticks
                async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, hdrs, lines):
                    assert status == 200
                    assert hdrs.get("x-accel-buffering") == "no"
                    hello = await _read_sse_frame(lines)
                    assert hello["event"] == "hello"

                    live_batch_1 = gen.next_batch(count=4, now_ms=now_ms - 5_000)
                    r_live = await client.post(
                        "/api/ingest/events?broadcast=true",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [ev.to_dict() for ev in live_batch_1]},
                    )
                    assert r_live.status_code == 200, r_live.text
                    assert r_live.json()["accepted"] == 4

                    # Fast scorer updated live account state without slow refit
                    states = rt.scorer.account_state_dicts()
                    assert len(states) > 0

                    # Verify live ticks streamed through LISTEN/NOTIFY
                    tick_frames = await _collect_until(
                        lines,
                        lambda fs: sum(1 for f in fs if f["event"] == "tick") >= 4,
                    )
                    received_ticks = [f for f in tick_frames if f["event"] == "tick"]
                    assert len(received_ticks) == 4
                    last_seen_seq = max(int(f["id"]) for f in received_ticks)

                    # 3. Execute BPMN control-plane sequence via /internal/bpmn/* callbacks
                    bpmn_ctx = {
                        "processInstanceId": "e2e-run-001",
                        "scenario": "baseline",
                        "trigger": "manual",
                    }
                    bpmn_headers = {"X-Internal-Bpmn-Token": BPMN_SECRET}
                    r_g = await client.post("/internal/bpmn/gather", headers=bpmn_headers, json=bpmn_ctx)
                    assert r_g.status_code == 200
                    r_v = await client.post("/internal/bpmn/validate_drift", headers=bpmn_headers, json=bpmn_ctx)
                    assert r_v.status_code == 200
                    r_rc = await client.post("/internal/bpmn/reclassify", headers=bpmn_headers, json=bpmn_ctx)
                    assert r_rc.status_code == 200
                    if r_v.json().get("driftSpike") or r_rc.json().get("newAlertCount", 0) > 0:
                        r_end = await client.post(
                            "/internal/bpmn/triage_alerts", headers=bpmn_headers, json=bpmn_ctx
                        )
                    else:
                        r_end = await client.post(
                            "/internal/bpmn/publish_snapshot", headers=bpmn_headers, json=bpmn_ctx
                        )
                    assert r_end.status_code == 200

                    # Verify bpmn_state & model_snapshot arrive on SSE
                    ctrl_frames = await _collect_until(
                        lines,
                        lambda fs: (
                            any(f["event"] == "bpmn_state" for f in fs)
                            and any(f["event"] == "model_snapshot" for f in fs)
                        ),
                    )
                    assert any(f["event"] == "bpmn_state" for f in ctrl_frames)
                    assert any(f["event"] == "model_snapshot" for f in ctrl_frames)

                # 4. Disconnect SSE, ingest 3 ticks while offline, reconnect with Last-Event-ID
                missed_batch = gen.next_batch(count=3, now_ms=now_ms - 2_000)
                r_missed = await client.post(
                    "/api/ingest/events?broadcast=true",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [ev.to_dict() for ev in missed_batch]},
                )
                assert r_missed.status_code == 200
                missed_wm = r_missed.json()["watermark_seq_id"]
                expected_missed_seqs = list(range(last_seen_seq + 1, missed_wm + 1))
                assert len(expected_missed_seqs) == 3

                async with _open_asgi_sse(
                    app,
                    "/api/stream?dim=ALL",
                    headers={"Last-Event-ID": str(last_seen_seq)},
                ) as (status, _hdrs, lines):
                    assert status == 200
                    replayed = await _collect_until(
                        lines,
                        lambda fs: sum(1 for f in fs if f["event"] == "tick") >= 3,
                    )
                    replayed_seqs = [int(f["id"]) for f in replayed if f["event"] == "tick"]
                    assert replayed_seqs == expected_missed_seqs
                    assert len(replayed_seqs) == len(set(replayed_seqs))

                # 5. Zoom-Out across all 5 presets: LIVE 60s (1s), 15m (10s), 6h (5m), 7d (1h), 12m (1d)
                query_now = max(now_ms, missed_batch[-1].ts_ms + 1_000)
                presets = [
                    (60_000, "1s"),
                    (15 * 60_000, "10s"),
                    (6 * 3_600_000, "5m"),
                    (7 * 86_400_000, "1h"),
                    (365 * 86_400_000, "1d"),
                ]
                for span_ms, expected_res in presets:
                    r_ser = await client.get(
                        "/api/series",
                        params={
                            "from": query_now - span_ms,
                            "to": query_now,
                            "bucket": "auto",
                            "dim": "ALL",
                            "max_points": 500,
                        },
                    )
                    assert r_ser.status_code == 200, r_ser.text
                    payload = r_ser.json()
                    assert payload["resolution"] == expected_res, (span_ms, payload["resolution"])
                    assert 1 <= len(payload["points"]) <= 500, (
                        f"Preset {expected_res} returned {len(payload['points'])} points"
                    )
                    assert payload["watermark_seq_id"] >= missed_wm

                # 6. Zoom-In Live Handoff: open SSE first, fetch 1s series, dedup by watermark_seq_id
                async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, _hdrs, lines):
                    assert status == 200
                    hello2 = await _read_sse_frame(lines)
                    assert hello2["event"] == "hello"

                    # Ingest 2 events BEFORE snapshot fetch, then 2 events AFTER snapshot fetch
                    pre_handoff = gen.next_batch(count=2, now_ms=now_ms - 1_000)
                    r_pre = await client.post(
                        "/api/ingest/events?broadcast=true",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [ev.to_dict() for ev in pre_handoff]},
                    )
                    assert r_pre.status_code == 200

                    r_win = await client.get(
                        "/api/series",
                        params={
                            "from": now_ms - 60_000,
                            "to": now_ms,
                            "bucket": "auto",
                            "dim": "ALL",
                            "max_points": 300,
                        },
                    )
                    assert r_win.status_code == 200
                    handoff_wm = int(r_win.json()["watermark_seq_id"])

                    post_handoff = gen.next_batch(count=2, now_ms=now_ms)
                    r_post = await client.post(
                        "/api/ingest/events?broadcast=true",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [ev.to_dict() for ev in post_handoff]},
                    )
                    assert r_post.status_code == 200
                    final_wm = int(r_post.json()["watermark_seq_id"])

                    buffered = await _collect_until(
                        lines,
                        lambda fs: sum(1 for f in fs if f["event"] == "tick") >= 4,
                    )
                    buffered_seqs = [int(f["id"]) for f in buffered if f["event"] == "tick"]
                    applied_after_handoff = [s for s in buffered_seqs if s > handoff_wm]
                    assert applied_after_handoff == list(range(handoff_wm + 1, final_wm + 1))
                    assert len(applied_after_handoff) == 2

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Real Flowable 7.1.0 + PostgreSQL 17 E2E Test (runs when BOTH env vars set)
# ---------------------------------------------------------------------------


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


@pytest.mark.skipif(
    not (DATABASE_URL and FLOWABLE_URL),
    reason="DATABASE_URL and FLOWABLE_URL must both be set for real Flowable + PG17 E2E test",
)
def test_e2e_real_flowable_and_postgres_control_plane_sse() -> None:
    """Real PG17 + Real Flowable 7.1.0 HTTP tasks -> /internal/bpmn/* -> LISTEN/NOTIFY -> SSE."""
    flowable_user = os.environ.get("FLOWABLE_USER", "rest-admin")
    flowable_pass = os.environ.get("FLOWABLE_PASSWORD") or os.environ.get("FLOWABLE_PASS", "test")
    callback_host = os.environ.get("FLOWABLE_CALLBACK_HOST", "host.docker.internal")

    # Verify Flowable ACT_* tables live in isolated `flowable` schema on PG17
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'flowable' AND table_name LIKE 'act_%'"
        ).fetchone()
        assert row is not None and int(row[0]) > 0, (
            "Expected Flowable ACT_* tables isolated in PostgreSQL schema 'flowable'"
        )

    schema = f"test_e2e_flw_{uuid.uuid4().hex[:12]}"
    pg_store = PostgresStore(DATABASE_URL, schema=schema)
    pg_store.init_schema()
    port = _free_tcp_port()

    cfg = ServerConfig(
        database_url=DATABASE_URL,
        flowable_url=FLOWABLE_URL,
        flowable_user=flowable_user,
        flowable_password=flowable_pass,
        api_internal_url=f"http://{callback_host}:{port}",
        ingest_token=INGEST_SECRET,
        admin_token=ADMIN_SECRET,
        internal_bpmn_token=BPMN_SECRET,
        demo_generator_enabled=False,
        monitor_interval_s=0.0,
        retention_interval_s=0.0,
        scorer_debounce_s=0.0,
        scorer_window_ms=86_400_000,
    )
    rt = LiveRuntime(config=cfg, store=pg_store)
    app = create_app(rt)

    uv_config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    async def _exercise() -> None:
        base_url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            # Wait for uvicorn server startup
            for _ in range(60):
                try:
                    hr = await client.get("/api/health")
                    if hr.status_code == 200:
                        health_body = hr.json()
                        assert health_body["db"] == "ok"
                        assert health_body["flowable"] == "ok"
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("Local uvicorn server did not become healthy in time")

            # Seed events into PG17 via /api/ingest/events
            now_ms = int(time.time() * 1000)
            gen = LiveEventGenerator(seed=2026, scenario="baseline", accounts=16)
            seed_events = [
                ev
                for batch in gen.generate_backfill(months=2, accounts=16, end_ts_ms=now_ms - 5_000)
                for ev in batch
            ]
            seed_events.extend(gen.next_batch(count=6, now_ms=now_ms))
            r_ing = await client.post(
                "/api/ingest/events?broadcast=false",
                headers={"X-Ingest-Token": INGEST_SECRET},
                json={"events": [ev.to_dict() for ev in seed_events]},
            )
            assert r_ing.status_code == 200, r_ing.text

            # Connect real SSE client over TCP to observe PG LISTEN/NOTIFY fan-out from Flowable
            collected: list[dict[str, Any]] = []
            sse_ready = asyncio.Event()
            sse_done = asyncio.Event()

            async def _sse_reader() -> None:
                async with client.stream("GET", "/api/stream?dim=ALL", timeout=30.0) as resp:
                    assert resp.status_code == 200
                    ev_name = "message"
                    data_buf: list[str] = []
                    async for raw_line in resp.aiter_lines():
                        if raw_line == "":
                            if data_buf:
                                frame = {
                                    "event": ev_name,
                                    "data": json.loads("\n".join(data_buf)),
                                }
                                collected.append(frame)
                                if ev_name == "hello":
                                    sse_ready.set()
                                has_bpmn = any(f["event"] == "bpmn_state" for f in collected)
                                has_snap = any(f["event"] == "model_snapshot" for f in collected)
                                if has_bpmn and has_snap:
                                    sse_done.set()
                                    return
                                data_buf.clear()
                            ev_name = "message"
                            continue
                        if raw_line.startswith(":"):
                            continue
                        if raw_line.startswith("event:"):
                            ev_name = raw_line[len("event:") :].strip()
                        elif raw_line.startswith("data:"):
                            data_buf.append(raw_line[len("data:") :].strip())

            reader_task = asyncio.create_task(_sse_reader())
            try:
                await asyncio.wait_for(sse_ready.wait(), timeout=10.0)

                # Trigger REAL Flowable 7.1.0 portfolioMonitor via /api/control/bpmn/trigger
                r_trig = await client.post(
                    "/api/control/bpmn/trigger",
                    headers={"X-Admin-Token": ADMIN_SECRET},
                    json={"scenario": "baseline"},
                )
                assert r_trig.status_code == 200, r_trig.text
                trig_body = r_trig.json()
                assert trig_body["mode"] == "flowable", trig_body
                run_id = trig_body["run_id"]
                assert isinstance(run_id, str) and len(run_id) > 0

                # Wait for SSE delivery of bpmn_state + model_snapshot via real PG LISTEN/NOTIFY
                await asyncio.wait_for(sse_done.wait(), timeout=20.0)
            finally:
                reader_task.cancel()
                try:
                    await reader_task
                except asyncio.CancelledError:
                    pass

            # Verify Flowable historic activity trace executed real HTTP callbacks
            async with FlowableClient(
                FLOWABLE_URL, username=flowable_user, password=flowable_pass
            ) as flw:
                trace = await flw.get_process_trace(run_id)
                activity_ids = [item["activity_id"] for item in trace]
                for expected_id in (
                    "startMonitor",
                    "gather_window",
                    "validate_and_drift",
                    "reclassify_portfolio",
                    "alert_or_drift_gate",
                ):
                    assert expected_id in activity_ids, (
                        f"Missing {expected_id} in Flowable trace: {activity_ids}"
                    )
                assert (
                    "publish_snapshot" in activity_ids or "triage_alerts" in activity_ids
                ), f"Neither terminal task executed in trace: {activity_ids}"

            bpmn_frames = [f for f in collected if f["event"] == "bpmn_state"]
            snap_frames = [f for f in collected if f["event"] == "model_snapshot"]
            assert len(bpmn_frames) >= 4
            assert len(snap_frames) >= 1

    try:
        asyncio.run(_exercise())
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        pg_store.close()
        _drop_pg_schema(schema)


# ---------------------------------------------------------------------------
# 4. Issue #18: Fraud-Wave Contract, Full Lifecycle E2E, PG17+Flowable & Blind Eval Bar
# ---------------------------------------------------------------------------

_NON_MERCHANT_CODES: frozenset[str] = frozenset({"1010", "1060", "1070", "1080", "1090", "1160"})
_FORBIDDEN_FRAUD_TRUTH_COLS: frozenset[str] = frozenset(
    {"is_fraud_truth", "fraud_signature_truth", "episode_id", "hard_negative_type"}
)


def _load_synth_csv_as_txn_events(
    dataset_dir: Path,
    scenario: str,
    *,
    scale: float = 1.0,
) -> list[TxnEvent]:
    """Convert canonical 7-table CSVs to chronological TxnEvents with zero truth access."""
    acct_meta: dict[str, tuple[float, str]] = {}
    with (dataset_dir / "accounts.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            acct_meta[row["account_id"]] = (
                round(float(row["credit_limit_amt"]) * scale, 2),
                row["fixed_payment_code"],
            )

    raw_rows: list[tuple[int, str, dict[str, str]]] = []
    with (dataset_dir / "cleared_transactions.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        assert not (_FORBIDDEN_FRAUD_TRUTH_COLS & set(reader.fieldnames)), (
            "Ground-truth fraud columns leaked into cleared_transactions.csv"
        )
        for row in reader:
            ts_ms = _parse_synth_ts_ms(row["txn_date"], row.get("txn_time", ""))
            raw_rows.append((ts_ms, row["transaction_id"], row))

    raw_rows.sort(key=lambda item: (item[0], item[1]))
    events: list[TxnEvent] = []
    for ts_ms, tid, row in raw_rows:
        code = row["txn_type_code"].strip()
        mcc = row.get("mcc", "").strip()
        dc_code = row.get("debit_credit_code", "DEBT").strip().upper()
        amt = round(abs(float(row["posting_amount"])) * scale, 2)
        signed = amt if dc_code == "DEBT" else -amt
        txn_curr = row.get("txn_currency", "756").strip()
        post_curr = row.get("posting_currency", "756").strip()
        is_fx = bool(txn_curr and post_curr and txn_curr != post_curr)
        is_stress = (code in STRESS_TXN_CODES) or (mcc in STRESS_MCCS)
        aid = row["account_id"]
        credit_limit, fixed_pay = acct_meta[aid]
        terminal_id = row.get("terminal_id", "").strip()
        card_present = (
            bool(terminal_id)
            and (mcc not in ECOM_MCCS)
            and (code not in _NON_MERCHANT_CODES)
        )
        events.append(
            TxnEvent(
                event_id=tid,
                ts_ms=ts_ms,
                event_type="cleared_txn",
                scenario=scenario,
                account_id=aid,
                txn_role=TXN_ROLE_MAP.get(code, "unknown"),
                mcc_group=MCC_TO_GROUP.get(mcc, "UNKNOWN") if mcc else "UNKNOWN",
                amount_chf=amt,
                signed_chf=signed,
                is_fx=is_fx,
                is_stress=is_stress,
                payload={
                    "txn_type_code": code,
                    "txn_semantic": TXN_SEMANTIC_MAP.get(code, "unknown"),
                    "mcc": mcc,
                    "txn_currency": txn_curr,
                    "posting_currency": post_curr,
                    "merchant_id": row.get("merchant_id", "").strip(),
                    "merchant_name": row.get("merchant_name", ""),
                    "merchant_city": row.get("merchant_city", ""),
                    "merchant_country": row.get("merchant_country", ""),
                    "terminal_id": terminal_id,
                    "card_present": card_present,
                    "debit_credit_code": dc_code,
                    "dcc_flag": row.get("dcc_flag", "0") == "1",
                    "credit_limit_chf": credit_limit,
                    "fixed_payment_code": fixed_pay,
                },
            )
        )
    return events


def _seed_endemic_baseline_history(
    gen: LiveEventGenerator,
    now_ms: int,
    *,
    months: int = 12,
    accounts: int = 24,
) -> list[TxnEvent]:
    """Build multi-month backfill plus recent 1h/15m baseline history (~0.2% endemic fraud)."""
    backfill_events = [
        ev
        for batch in gen.generate_backfill(
            months=months,
            accounts=accounts,
            end_ts_ms=now_ms - 6 * 3_600_000,
        )
        for ev in batch
    ]
    # Populate 5 recent 1h buckets (~0.2% endemic fraud via 1 impossible-travel pair in 250 txns)
    # plus 15m/5m points so all 5 zoom presets and 1h SPC baseline seeding are populated.
    hour_ms = 3_600_000
    recent_events: list[TxnEvent] = []
    seq = 0
    for h in range(5, 0, -1):
        bucket_start = now_ms - h * hour_ms
        for k in range(50):
            seq += 1
            acct_id = f"ACC-BASE-{k % 25 + 1:04d}"
            recent_events.append(
                TxnEvent(
                    event_id=f"bf-endemic-h{h}-{seq:05d}",
                    ts_ms=bucket_start + k * 60_000,
                    event_type="cleared_txn",
                    scenario="baseline",
                    account_id=acct_id,
                    txn_role="organic_spend",
                    mcc_group="10",
                    amount_chf=55.0 + float((k * 7) % 45),
                    signed_chf=55.0 + float((k * 7) % 45),
                    is_fx=False,
                    is_stress=False,
                    payload={
                        "txn_type_code": "1030",
                        "txn_semantic": "retail",
                        "mcc": "5411",
                        "txn_currency": "756",
                        "posting_currency": "756",
                        "merchant_id": f"800000000000{k:03d}",
                        "merchant_city": "ZURICH",
                        "merchant_country": "CHE",
                        "terminal_id": f"TERM{k:04d}",
                        "card_present": True,
                        "credit_limit_chf": 6000.0,
                        "fixed_payment_code": "FULL",
                    },
                )
            )
    # Inject 1 endemic fraud pair (~1/252 ≈ 0.4% -> ~0.2% median across 5 hourly buckets)
    endemic_ts = now_ms - 3 * hour_ms + 120_000
    recent_events.extend(
        [
            TxnEvent(
                event_id="bf-endemic-fraud-1",
                ts_ms=endemic_ts,
                event_type="cleared_txn",
                scenario="baseline",
                account_id="ACC-ENDEMIC-001",
                txn_role="organic_spend",
                mcc_group="20",
                amount_chf=62.0,
                signed_chf=62.0,
                is_fx=False,
                is_stress=False,
                payload={
                    "txn_type_code": "1030",
                    "txn_semantic": "retail",
                    "mcc": "5812",
                    "txn_currency": "756",
                    "posting_currency": "756",
                    "merchant_id": "810000000000001",
                    "merchant_city": "ZURICH",
                    "merchant_country": "CHE",
                    "terminal_id": "TERMEND1",
                    "card_present": True,
                    "credit_limit_chf": 6000.0,
                    "fixed_payment_code": "FULL",
                },
            ),
            TxnEvent(
                event_id="bf-endemic-fraud-2",
                ts_ms=endemic_ts + 1_200_000,
                event_type="cleared_txn",
                scenario="baseline",
                account_id="ACC-ENDEMIC-001",
                txn_role="organic_spend",
                mcc_group="51",
                amount_chf=240.0,
                signed_chf=240.0,
                is_fx=True,
                is_stress=False,
                payload={
                    "txn_type_code": "1030",
                    "txn_semantic": "retail",
                    "mcc": "7011",
                    "txn_currency": "840",
                    "posting_currency": "756",
                    "merchant_id": "810000000000002",
                    "merchant_city": "NEW YORK",
                    "merchant_country": "USA",
                    "terminal_id": "TERMEND2",
                    "card_present": True,
                    "credit_limit_chf": 6000.0,
                    "fixed_payment_code": "FULL",
                },
            ),
        ]
    )
    # Add recent 15m and 3m benign baseline ticks so 10s & 5m presets have baseline coverage
    for offset_ms in (12 * 60_000, 4 * 60_000):
        recent_events.extend(gen.next_batch(count=4, now_ms=now_ms - offset_ms))

    all_events = backfill_events + recent_events
    all_events.sort(key=lambda ev: (ev.ts_ms, ev.event_id))
    return all_events


def test_ci_contract_validates_fraud_wave_scenario() -> None:
    """ci/contract.sh ci-heavy must validate fraud-wave alongside all 5 existing scenarios."""
    contract = (REPO_ROOT / "ci" / "contract.sh").read_text(encoding="utf-8")
    for sc in (
        "baseline",
        "recession-stress",
        "affluent-fx-skew",
        "prod-dirty-noise",
        "abrupt-drift",
        "fraud-wave",
    ):
        assert sc in contract, f"ci/contract.sh missing scenario {sc!r}"
    assert "statement_math_ok_rate == 1.0" in contract
    # Ensure both the bash generator loop and the Python load_dataset validation include fraud-wave
    assert contract.count("fraud-wave") >= 2, (
        "ci/contract.sh must both generate and validate fraud-wave in ci-heavy"
    )


def test_e2e_fraud_wave_lifecycle_spc_sse_zoom_and_recovery(e2e_store: EventStore) -> None:
    """Full fraud-wave E2E (InMemory in ci-light AND PG17 in ci-heavy):
    Baseline backfill (~0.2% endemic) -> Seed mu_0 -> POST /api/control/fraud-wave ->
    Live 7-Signature Detection -> EWMA+CUSUM NORMAL->ELEVATED->SURGE ->
    SSE fraud_surge + FRAUD_SIGNATURE + FRAUD_SURGE alerts ->
    /api/series fraud_count/fraud_chf + ucl_warn/ucl_crit across all 5 zoom presets ->
    Wave expires -> Recovery to NORMAL.
    """

    async def _run() -> None:
        now_ms = int(time.time() * 1000)
        cfg = ServerConfig(
            ingest_token=INGEST_SECRET,
            admin_token=ADMIN_SECRET,
            internal_bpmn_token=BPMN_SECRET,
            sse_queue_size=1024,
            demo_generator_enabled=False,
            monitor_interval_s=0.0,
            retention_interval_s=0.0,
            scorer_debounce_s=0.0,
            scorer_window_ms=86_400_000,
            alert_cooldown_s=300.0,
        )
        gen = LiveEventGenerator(
            seed=2026,
            scenario="baseline",
            rate_per_sec=4.0,
            accounts=120,
            start_ts_ms=now_ms - 15 * 60_000,
        )
        rt = LiveRuntime(config=cfg, store=e2e_store, generator=gen)
        app = create_app(rt)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Baseline backfill (~0.2% endemic fraud) with broadcast=false
                baseline_events = _seed_endemic_baseline_history(
                    gen, now_ms, months=12, accounts=24
                )
                for i in range(0, len(baseline_events), 2000):
                    chunk = [ev.to_dict() for ev in baseline_events[i : i + 2000]]
                    r_bf = await client.post(
                        "/api/ingest/events?broadcast=false",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": chunk},
                    )
                    assert r_bf.status_code == 200, r_bf.text
                    assert r_bf.json()["accepted"] == len(chunk)

                # 2. Seed surge baseline mu_0 from historical rollups
                mu0, sigma0 = rt.seed_fraud_baseline(now_ms=now_ms)
                assert 0.0 <= mu0 <= 0.02
                assert sigma0 > 0.0
                spc0 = rt.fraud_surge_monitor.spc_params()
                assert float(spc0["ucl_warn"]) > float(spc0["baseline_fraud_rate"])
                assert float(spc0["ucl_crit"]) > float(spc0["ucl_warn"])

                h_init = await client.get("/api/health")
                assert h_init.status_code == 200
                assert h_init.json()["fraud_surge_state"] == "NORMAL"

                # 3. Open live SSE stream, trigger POST /api/control/fraud-wave, ingest wave batches
                async with _open_asgi_sse(app, "/api/stream?dim=ALL") as (status, hdrs, lines):
                    assert status == 200
                    assert hdrs.get("x-accel-buffering") == "no"
                    hello = await _read_sse_frame(lines)
                    assert hello["event"] == "hello"

                    r_wave = await client.post(
                        "/api/control/fraud-wave",
                        headers={"X-Admin-Token": ADMIN_SECRET},
                        json={
                            "signature_mix": "mixed",
                            "duration_s": 30,
                            "intensity": 8.0,
                        },
                    )
                    assert r_wave.status_code == 200, r_wave.text
                    wave_info = r_wave.json()
                    assert wave_info["status"] == "ok"
                    assert wave_info["signature_mix"] == "mixed"
                    assert wave_info["episodes_queued"] >= 7
                    active_until_ms = int(wave_info["active_until_ms"])
                    wave_start_ms = active_until_ms - 30_000

                    # Drain wave ticks across the 30s active window in multiple live batches
                    last_wave_ts = wave_start_ms
                    for step in range(12):
                        batch_ts = wave_start_ms + step * 2_500
                        batch = gen.next_batch(count=14, now_ms=batch_ts)
                        last_wave_ts = max(last_wave_ts, batch[-1].ts_ms)
                        r_ing = await client.post(
                            "/api/ingest/events?broadcast=true",
                            headers={"X-Ingest-Token": INGEST_SECRET},
                            json={"events": [ev.to_dict() for ev in batch]},
                        )
                        assert r_ing.status_code == 200, r_ing.text

                    # Collect SSE frames until SURGE, FRAUD_SIGNATURE, and CRITICAL FRAUD_SURGE arrive
                    def _wave_sse_ready(frames: list[dict[str, Any]]) -> bool:
                        surge_states = {
                            f["data"]["state"]
                            for f in frames
                            if f["event"] == "fraud_surge"
                        }
                        has_sig_alert = any(
                            f["event"] == "alert"
                            and f["data"].get("alert_type") == "FRAUD_SIGNATURE"
                            for f in frames
                        )
                        has_crit_surge_alert = any(
                            f["event"] == "alert"
                            and f["data"].get("alert_type") == "FRAUD_SURGE"
                            and f["data"].get("severity") == "CRITICAL"
                            for f in frames
                        )
                        return (
                            {"ELEVATED", "SURGE"} <= surge_states
                            and has_sig_alert
                            and has_crit_surge_alert
                        )

                    wave_frames = await _collect_until(lines, _wave_sse_ready, timeout=15.0)
                    surge_events = [f["data"] for f in wave_frames if f["event"] == "fraud_surge"]
                    surge_states_seq = [s["state"] for s in surge_events]
                    assert "ELEVATED" in surge_states_seq
                    assert "SURGE" in surge_states_seq
                    assert surge_states_seq.index("ELEVATED") < surge_states_seq.index("SURGE")

                    alert_events = [f["data"] for f in wave_frames if f["event"] == "alert"]
                    fraud_sig_alerts = [
                        a for a in alert_events if a["alert_type"] == "FRAUD_SIGNATURE"
                    ]
                    fraud_surge_alerts = [
                        a for a in alert_events if a["alert_type"] == "FRAUD_SURGE"
                    ]
                    assert len(fraud_sig_alerts) >= 1
                    assert any(
                        a["severity"] == "CRITICAL"
                        and a["recommended_action"]
                        == "SOC Fraud Wave Escalation & Rule Tightening"
                        for a in fraud_surge_alerts
                    )

                    # Verify health & snapshot during active SURGE
                    h_surge = await client.get("/api/health")
                    assert h_surge.status_code == 200
                    assert h_surge.json()["fraud_surge_state"] == "SURGE"

                    snap_resp = await client.get("/api/snapshot?fraud_limit=100")
                    assert snap_resp.status_code == 200
                    snap_body = snap_resp.json()
                    assert snap_body["fraud_surge"] is not None
                    assert snap_body["fraud_surge"]["state"] == "SURGE"
                    recent_fraud = snap_body["recent_fraud"]
                    assert len(recent_fraud) >= 3
                    detected_sigs = {
                        sig for ev in recent_fraud for sig in ev["fraud_signatures"]
                    }
                    assert detected_sigs <= set(ALLOWED_FRAUD_SIGNATURES)
                    assert len(detected_sigs) >= 2, (
                        f"Expected multi-signature live detection, got {detected_sigs}"
                    )

                    # 4. Verify /api/series fraud_count, fraud_chf & UCL overlays across all 5 zoom presets
                    query_to = last_wave_ts + 1_000
                    presets = [
                        (60_000, "1s"),
                        (15 * 60_000, "10s"),
                        (6 * 3_600_000, "5m"),
                        (7 * 86_400_000, "1h"),
                        (365 * 86_400_000, "1d"),
                    ]
                    for span_ms, expected_res in presets:
                        r_ser = await client.get(
                            "/api/series",
                            params={
                                "from": query_to - span_ms,
                                "to": query_to,
                                "bucket": "auto",
                                "dim": "ALL",
                                "max_points": 500,
                            },
                        )
                        assert r_ser.status_code == 200, r_ser.text
                        ser = r_ser.json()
                        assert ser["resolution"] == expected_res
                        assert 1 <= len(ser["points"]) <= 500
                        assert ser["baseline_fraud_rate"] is not None
                        assert ser["ucl_warn"] is not None
                        assert ser["ucl_crit"] is not None
                        assert ser["ucl_crit"] > ser["ucl_warn"] > ser["baseline_fraud_rate"]
                        total_fc = sum(int(p["fraud_count"]) for p in ser["points"])
                        total_fchf = sum(float(p["fraud_chf"]) for p in ser["points"])
                        assert total_fc > 0, f"Preset {expected_res} missing fraud_count"
                        assert total_fchf > 0.0, f"Preset {expected_res} missing fraud_chf"

                    # 5. Wave expires -> advance past wave + 10m detector / 5m SPC windows & recover to NORMAL
                    recovery_base_ms = max(active_until_ms, last_wave_ts) + 610_000
                    for calm_idx in range(6):
                        calm_ts = recovery_base_ms + calm_idx * 20_000
                        calm_batch = gen.next_batch(count=12, now_ms=calm_ts)
                        r_calm = await client.post(
                            "/api/ingest/events?broadcast=true",
                            headers={"X-Ingest-Token": INGEST_SECRET},
                            json={"events": [ev.to_dict() for ev in calm_batch]},
                        )
                        assert r_calm.status_code == 200, r_calm.text
                        if rt.fraud_surge_monitor.state == "NORMAL":
                            break
                    assert rt.fraud_surge_monitor.state == "NORMAL"

                    rec_frames = await _collect_until(
                        lines,
                        lambda fs: any(
                            f["event"] == "fraud_surge" and f["data"]["state"] == "NORMAL"
                            for f in fs
                        ),
                        timeout=15.0,
                    )
                    assert any(
                        f["event"] == "fraud_surge" and f["data"]["state"] == "NORMAL"
                        for f in rec_frames
                    )

                    h_rec = await client.get("/api/health")
                    assert h_rec.status_code == 200
                    assert h_rec.json()["fraud_surge_state"] == "NORMAL"

    asyncio.run(_run())


async def _wait_for_flowable_trace(
    flw: Any,
    run_id: str,
    required_activity: str,
    *,
    timeout_s: float = 10.0,
    poll_s: float = 0.1,
) -> list[dict[str, Any]]:
    """Poll Flowable historic trace until `required_activity` commits or timeout elapses."""
    deadline = time.monotonic() + timeout_s
    trace: list[dict[str, Any]] = []
    while True:
        trace = list(await flw.get_process_trace(run_id))
        if any(item.get("activity_id") == required_activity for item in trace):
            return trace
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return trace
        await asyncio.sleep(min(poll_s, remaining))


def test_wait_for_flowable_trace_polls_until_terminal_activity() -> None:
    """Bounded poll waits through uncommitted PG READ COMMITTED trace until endAlert lands."""

    class _FakeFlowable:
        def __init__(self, responses: list[list[dict[str, Any]]]) -> None:
            self._responses = responses
            self.calls = 0

        async def get_process_trace(self, run_id: str) -> list[dict[str, Any]]:
            assert run_id == "pi-42"
            idx = min(self.calls, len(self._responses) - 1)
            self.calls += 1
            return self._responses[idx]

    async def _run() -> None:
        # Simulates Flowable still committing: [] -> partial without endAlert -> full with endAlert
        fake = _FakeFlowable(
            [
                [],
                [{"activity_id": "startMonitor"}, {"activity_id": "triage_alerts"}],
                [
                    {"activity_id": "startMonitor"},
                    {"activity_id": "triage_alerts"},
                    {"activity_id": "endAlert"},
                ],
            ]
        )
        trace = await _wait_for_flowable_trace(
            fake, "pi-42", "endAlert", timeout_s=1.0, poll_s=0.01
        )
        assert fake.calls == 3
        assert [item["activity_id"] for item in trace] == [
            "startMonitor",
            "triage_alerts",
            "endAlert",
        ]

        # Bounded timeout returns last observed trace without hanging
        stalled = _FakeFlowable([[{"activity_id": "triage_alerts"}]])
        partial = await _wait_for_flowable_trace(
            stalled, "pi-42", "endAlert", timeout_s=0.05, poll_s=0.01
        )
        assert stalled.calls >= 2
        assert [item["activity_id"] for item in partial] == ["triage_alerts"]

    asyncio.run(_run())


@pytest.mark.skipif(
    not (DATABASE_URL and FLOWABLE_URL),
    reason="DATABASE_URL and FLOWABLE_URL must both be set for real Flowable + PG17 fraud E2E test",
)
def test_e2e_real_flowable_and_postgres_fraud_surge_escalation() -> None:
    """Real PG17 + Real Flowable 7.1.0 fraud-surge E2E (mandatory non-skip in ci-heavy):
    fraudSurge=True -> Flowable portfolioMonitor -> /internal/bpmn/validate_drift ->
    alert_or_drift_gate (flow_alert) -> /internal/bpmn/triage_alerts -> endAlert,
    assigning 'SOC Fraud Wave Escalation & Rule Tightening' and streaming bpmn_state + fraud_surge over PG SSE.
    """
    flowable_user = os.environ.get("FLOWABLE_USER", "rest-admin")
    flowable_pass = os.environ.get("FLOWABLE_PASSWORD") or os.environ.get("FLOWABLE_PASS", "test")
    callback_host = os.environ.get("FLOWABLE_CALLBACK_HOST", "host.docker.internal")

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'flowable' AND table_name LIKE 'act_%'"
        ).fetchone()
        assert row is not None and int(row[0]) > 0, (
            "Expected Flowable ACT_* tables isolated in PostgreSQL schema 'flowable'"
        )

    schema = f"test_e2e_fraud_flw_{uuid.uuid4().hex[:12]}"
    pg_store = PostgresStore(DATABASE_URL, schema=schema)
    pg_store.init_schema()
    port = _free_tcp_port()

    now_ms = int(time.time() * 1000)
    gen = LiveEventGenerator(
        seed=2026,
        scenario="baseline",
        rate_per_sec=4.0,
        accounts=120,
        start_ts_ms=now_ms - 15 * 60_000,
    )
    cfg = ServerConfig(
        database_url=DATABASE_URL,
        flowable_url=FLOWABLE_URL,
        flowable_user=flowable_user,
        flowable_password=flowable_pass,
        api_internal_url=f"http://{callback_host}:{port}",
        ingest_token=INGEST_SECRET,
        admin_token=ADMIN_SECRET,
        internal_bpmn_token=BPMN_SECRET,
        demo_generator_enabled=False,
        monitor_interval_s=0.0,
        retention_interval_s=0.0,
        scorer_debounce_s=0.0,
        scorer_window_ms=86_400_000,
        alert_cooldown_s=300.0,
    )
    rt = LiveRuntime(config=cfg, store=pg_store, generator=gen)
    app = create_app(rt)

    uv_config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    async def _exercise() -> None:
        base_url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            for _ in range(60):
                try:
                    hr = await client.get("/api/health")
                    if hr.status_code == 200:
                        health_body = hr.json()
                        assert health_body["db"] == "ok"
                        assert health_body["flowable"] == "ok"
                        assert health_body["fraud_surge_state"] == "NORMAL"
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("Local uvicorn server did not become healthy in time")

            # Seed baseline history into PG17 and calibrate Surge SPC mu_0
            seed_events = _seed_endemic_baseline_history(gen, now_ms, months=2, accounts=20)
            for i in range(0, len(seed_events), 2000):
                r_ing = await client.post(
                    "/api/ingest/events?broadcast=false",
                    headers={"X-Ingest-Token": INGEST_SECRET},
                    json={"events": [ev.to_dict() for ev in seed_events[i : i + 2000]]},
                )
                assert r_ing.status_code == 200, r_ing.text
            rt.seed_fraud_baseline(now_ms=now_ms)

            # Observe real PG17 LISTEN/NOTIFY SSE frames (fraud_surge + alert + bpmn_state)
            collected: list[dict[str, Any]] = []
            sse_ready = asyncio.Event()
            sse_done = asyncio.Event()

            def _is_complete() -> bool:
                has_surge = any(
                    f["event"] == "fraud_surge" and f["data"].get("state") == "SURGE"
                    for f in collected
                )
                has_soc_alert = any(
                    f["event"] == "alert"
                    and f["data"].get("alert_type") == "FRAUD_SURGE"
                    and f["data"].get("severity") == "CRITICAL"
                    and f["data"].get("recommended_action")
                    == "SOC Fraud Wave Escalation & Rule Tightening"
                    for f in collected
                )
                has_triage_done = any(
                    f["event"] == "bpmn_state"
                    and f["data"].get("task_id") == "triage_alerts"
                    and f["data"].get("status") == "COMPLETED"
                    for f in collected
                )
                return has_surge and has_soc_alert and has_triage_done

            async def _sse_reader() -> None:
                async with client.stream("GET", "/api/stream?dim=ALL", timeout=40.0) as resp:
                    assert resp.status_code == 200
                    ev_name = "message"
                    data_buf: list[str] = []
                    async for raw_line in resp.aiter_lines():
                        if raw_line == "":
                            if data_buf:
                                frame = {
                                    "event": ev_name,
                                    "data": json.loads("\n".join(data_buf)),
                                }
                                collected.append(frame)
                                if ev_name == "hello":
                                    sse_ready.set()
                                if _is_complete():
                                    sse_done.set()
                                    return
                                data_buf.clear()
                            ev_name = "message"
                            continue
                        if raw_line.startswith(":"):
                            continue
                        if raw_line.startswith("event:"):
                            ev_name = raw_line[len("event:") :].strip()
                        elif raw_line.startswith("data:"):
                            data_buf.append(raw_line[len("data:") :].strip())

            reader_task = asyncio.create_task(_sse_reader())
            try:
                await asyncio.wait_for(sse_ready.wait(), timeout=10.0)

                # Trigger live fraud wave via admin endpoint & ingest wave batches to hit SURGE
                r_wave = await client.post(
                    "/api/control/fraud-wave",
                    headers={"X-Admin-Token": ADMIN_SECRET},
                    json={"signature_mix": "mixed", "duration_s": 30, "intensity": 8.0},
                )
                assert r_wave.status_code == 200, r_wave.text
                active_until_ms = int(r_wave.json()["active_until_ms"])
                wave_start_ms = active_until_ms - 30_000

                for step in range(10):
                    batch = gen.next_batch(count=14, now_ms=wave_start_ms + step * 2_500)
                    r_b = await client.post(
                        "/api/ingest/events?broadcast=true",
                        headers={"X-Ingest-Token": INGEST_SECRET},
                        json={"events": [ev.to_dict() for ev in batch]},
                    )
                    assert r_b.status_code == 200, r_b.text
                    if rt.fraud_surge_monitor.state == "SURGE":
                        break

                assert rt.fraud_surge_monitor.state == "SURGE"
                await asyncio.wait_for(sse_done.wait(), timeout=25.0)
            finally:
                reader_task.cancel()
                try:
                    await reader_task
                except asyncio.CancelledError:
                    pass

            # Verify SSE frames delivered via PG17 LISTEN/NOTIFY
            bpmn_frames = [f["data"] for f in collected if f["event"] == "bpmn_state"]
            surge_frames = [f["data"] for f in collected if f["event"] == "fraud_surge"]
            alert_frames = [f["data"] for f in collected if f["event"] == "alert"]

            assert any(s["state"] == "SURGE" for s in surge_frames)
            assert any(
                a["alert_type"] == "FRAUD_SURGE"
                and a["recommended_action"] == "SOC Fraud Wave Escalation & Rule Tightening"
                for a in alert_frames
            )
            assert any(
                b["task_id"] == "validate_and_drift"
                and b["status"] == "COMPLETED"
                and b["payload_summary"].get("fraudSurge") is True
                for b in bpmn_frames
            )
            assert any(
                b["task_id"] == "alert_or_drift_gate"
                and b["status"] == "GATEWAY_TAKEN"
                and b["branch"] == "alert"
                for b in bpmn_frames
            )

            triage_completed = [
                b
                for b in bpmn_frames
                if b["task_id"] == "triage_alerts" and b["status"] == "COMPLETED"
            ]
            assert triage_completed, f"Missing triage_alerts COMPLETED in {bpmn_frames!r}"
            run_id = str(triage_completed[-1]["run_id"])
            assert run_id and not run_id.startswith("local-"), (
                f"Expected real Flowable processInstanceId, got fallback run_id={run_id!r}"
            )

            # Verify real Flowable 7.1.0 historic trace took flow_alert -> triage_alerts ->
            # review_triaged_alerts (human userTask), then claim/complete it and verify endAlert.
            async with FlowableClient(
                FLOWABLE_URL, username=flowable_user, password=flowable_pass
            ) as flw:
                await _wait_for_flowable_trace(
                    flw, run_id, "review_triaged_alerts", timeout_s=10.0, poll_s=0.1
                )
                open_tasks = await flw.list_tasks(size=50)
                matching_tasks = [t for t in open_tasks if t["process_instance_id"] == run_id]
                assert matching_tasks, f"Expected review_triaged_alerts userTask for {run_id}"
                tid = matching_tasks[0]["id"]
                await flw.claim_task(tid, "operator")
                await flw.complete_task(
                    tid, variables={"resolutionDecision": "APPROVED", "resolvedBy": "operator"}
                )
                trace = await _wait_for_flowable_trace(
                    flw, run_id, "endAlert", timeout_s=10.0, poll_s=0.1
                )
                activity_ids = [item["activity_id"] for item in trace]
                for expected_id in (
                    "startMonitor",
                    "gather_window",
                    "validate_and_drift",
                    "reclassify_portfolio",
                    "alert_or_drift_gate",
                    "triage_alerts",
                    "review_triaged_alerts",
                    "endAlert",
                ):
                    assert expected_id in activity_ids, (
                        f"Missing {expected_id} in real Flowable fraud-surge trace: {activity_ids}"
                    )
                assert "publish_snapshot" not in activity_ids
                assert "endNormal" not in activity_ids

    try:
        asyncio.run(_exercise())
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        pg_store.close()
        _drop_pg_schema(schema)


def test_blind_fraud_eval_bar(tmp_path: Path) -> None:
    """Blind fraud evaluation bar on synth/generate.py datasets with strictly isolated truth CSVs:
    - Signature episode recall >= 0.85
    - Hard-negative false-positive rate <= 0.02
    - 1.8x CHF scale-invariance agreement >= 0.98
    """
    fw_dir = tmp_path / "fraud_wave"
    fw_truth = tmp_path / "fraud_wave_truth.csv"
    fw_fraud_truth = tmp_path / "fraud_wave_fraud_truth.csv"

    bl_dir = tmp_path / "baseline_endemic"
    bl_truth = tmp_path / "baseline_truth.csv"
    bl_fraud_truth = tmp_path / "baseline_fraud_truth.csv"

    generate_dataset(
        customers_n=250,
        months=4,
        end_ym="2026-11",
        seed=2026,
        out_dir=fw_dir,
        scenario="fraud-wave",
        truth_out=fw_truth,
        fraud_truth_out=fw_fraud_truth,
    )
    generate_dataset(
        customers_n=250,
        months=4,
        end_ym="2026-11",
        seed=2026,
        out_dir=bl_dir,
        scenario="baseline",
        truth_out=bl_truth,
        fraud_truth_out=bl_fraud_truth,
        endemic_fraud=True,
    )

    # 1. Blind peer-group context via CustomerClassifier (ZERO truth access)
    fw_bundle = load_dataset(fw_dir)
    assert fw_bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    fw_preds = CustomerClassifier(seed=2026).fit_predict(fw_bundle).predictions
    fw_peer_ctx = {
        str(aid): {
            "customer_segment": row["customer_segment"],
            "spend_persona": row["spend_persona"],
            "trajectory_class": row["trajectory_class"],
        }
        for aid, row in fw_preds.iterrows()
    }

    bl_bundle = load_dataset(bl_dir)
    assert bl_bundle.diagnostics.statement_math_ok_rate == pytest.approx(1.0, abs=1e-6)
    bl_preds = CustomerClassifier(seed=2026).fit_predict(bl_bundle).predictions
    bl_peer_ctx = {
        str(aid): {
            "customer_segment": row["customer_segment"],
            "spend_persona": row["spend_persona"],
            "trajectory_class": row["trajectory_class"],
        }
        for aid, row in bl_preds.iterrows()
    }

    # 2. Run FraudSignatureDetector completely blind on 1.0x and 1.8x CHF-rescaled fraud-wave
    fw_events_1x = _load_synth_csv_as_txn_events(fw_dir, "fraud-wave", scale=1.0)
    fw_events_18x = _load_synth_csv_as_txn_events(fw_dir, "fraud-wave", scale=1.8)
    fw_res_1x = FraudSignatureDetector().score_batch(fw_events_1x, peer_context=fw_peer_ctx)
    fw_res_18x = FraudSignatureDetector().score_batch(fw_events_18x, peer_context=fw_peer_ctx)

    # 3. Run FraudSignatureDetector completely blind on hard-negative endemic baseline
    bl_events = _load_synth_csv_as_txn_events(bl_dir, "baseline", scale=1.0)
    bl_res = FraudSignatureDetector().score_batch(bl_events, peer_context=bl_peer_ctx)

    # 4. Score against isolated truth CSVs AFTER blind inference is complete
    scored_fw_by_id = {ev.event_id: ev for ev in fw_res_1x.events}
    fraud_episodes: dict[str, list[str]] = defaultdict(list)
    episode_sig: dict[str, str] = {}
    with fw_fraud_truth.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["is_fraud_truth"] == "1":
                ep_id = row["episode_id"]
                fraud_episodes[ep_id].append(row["transaction_id"])
                episode_sig[ep_id] = row["fraud_signature_truth"]

    assert set(episode_sig.values()) == set(ALLOWED_FRAUD_SIGNATURES), (
        f"Expected all 7 signatures in blind eval, missing {set(ALLOWED_FRAUD_SIGNATURES) - set(episode_sig.values())}"
    )
    caught_episodes = sum(
        1
        for tids in fraud_episodes.values()
        if any(scored_fw_by_id[tid].is_fraud_suspect for tid in tids)
    )
    episode_recall = caught_episodes / len(fraud_episodes)
    assert episode_recall >= 0.85, (
        f"Blind fraud signature episode recall {episode_recall:.4f} "
        f"({caught_episodes}/{len(fraud_episodes)}) below bar 0.85"
    )

    # Hard-negative FPR (and overall benign FPR) on endemic baseline
    scored_bl_by_id = {ev.event_id: ev for ev in bl_res.events}
    hn_total = 0
    hn_fp = 0
    hn_seen: set[str] = set()
    benign_total = 0
    benign_fp = 0
    with bl_fraud_truth.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["is_fraud_truth"] == "0":
                ev = scored_bl_by_id[row["transaction_id"]]
                benign_total += 1
                if ev.is_fraud_suspect:
                    benign_fp += 1
                hn_type = row.get("hard_negative_type", "").strip()
                if hn_type:
                    hn_seen.add(hn_type)
                    hn_total += 1
                    if ev.is_fraud_suspect:
                        hn_fp += 1

    assert set(HARD_NEGATIVE_TYPES) <= hn_seen, (
        f"Missing hard-negative types in baseline: {set(HARD_NEGATIVE_TYPES) - hn_seen}"
    )
    hn_fpr = hn_fp / hn_total
    benign_fpr = benign_fp / benign_total
    assert hn_fpr <= 0.02, f"Hard-negative FPR {hn_fpr:.4f} ({hn_fp}/{hn_total}) exceeds 0.02"
    assert benign_fpr <= 0.02, (
        f"Benign baseline FPR {benign_fpr:.4f} ({benign_fp}/{benign_total}) exceeds 0.02"
    )

    # 1.8x CHF scale-invariance agreement >= 0.98
    matches = sum(
        1
        for a, b in zip(fw_res_1x.events, fw_res_18x.events, strict=True)
        if a.is_fraud_suspect == b.is_fraud_suspect and a.fraud_signatures == b.fraud_signatures
    )
    scale_agreement = matches / len(fw_res_1x.events)
    assert scale_agreement >= 0.98, (
        f"1.8x CHF scale-invariance agreement {scale_agreement:.4f} below bar 0.98"
    )

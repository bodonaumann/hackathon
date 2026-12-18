"""Bootstrap pgAdmin 4 SSO users, passwordless PG17 server, and pre-configured Query Tool."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import pathlib
import sqlite3
import subprocess
from typing import Any

import psycopg
from cryptography.fernet import Fernet

OPERATOR_WORKBENCH_SQL = """\
-- ============================================================================
-- Hackathon PostgreSQL 17 — Operator Query Tool Workbench
-- Connected via SSO + .pgpass as table-owner `hackathon` (DML + Schema DDL).
-- Tip: Highlight any query block and press F5 (or click Execute), or use the
--      Macros menu (Ctrl+1 .. Ctrl+6) / Open File (01_*, 02_*.sql).
-- ============================================================================

-- 1) Public schema overview: all tables, live row estimates, and disk size
SELECT
    c.relname AS table_name,
    GREATEST(c.reltuples::bigint, 0) AS approx_rows,
    pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind = 'r'
ORDER BY pg_total_relation_size(c.oid) DESC, c.relname;

-- 2) Sample open customer accounts (CHF normalized view)
SELECT
    a.account_id,
    a.owner_customer_id,
    c.customer_type,
    a.product,
    a.account_status_code,
    a.credit_limit_chf,
    a.payment_history
FROM public.accounts_chf a
JOIN public.customers c ON c.customer_id = a.owner_customer_id
WHERE a.account_status_code = 'OPEN'
ORDER BY a.credit_limit_chf DESC NULLS LAST
LIMIT 25;

-- 3) Recent fraud & risk alert cases
SELECT
    alert_id,
    to_timestamp(ts_ms / 1000.0) AS raised_at,
    account_id,
    alert_type,
    severity,
    scenario,
    summary
FROM public.alert_cases
ORDER BY ts_ms DESC
LIMIT 25;

-- 4) Safe Schema Extension Example (uncomment to add a column idempotently)
-- BEGIN;
-- ALTER TABLE public.accounts
--     ADD COLUMN IF NOT EXISTS operator_review_note TEXT;
-- COMMIT;
"""

SCHEMA_DDL_TEMPLATES_SQL = """\
-- ============================================================================
-- Hackathon PostgreSQL 17 — Safe Schema Restructuring & DDL Templates
-- Connected as schema/table owner `hackathon` across `public`, `flowable`, `inspector`.
-- ============================================================================

-- A) Inspect columns, data types, nullability, and defaults for any table
SELECT
    table_name,
    ordinal_position AS pos,
    column_name,
    data_type,
    is_nullable,
    column_default
FROM information_schema.columns
WHERE table_schema = 'public'
  AND table_name IN (
      'customers', 'accounts', 'cards',
      'account_statements', 'cleared_transactions',
      'authorized_transactions', 'alert_cases', 'user_profiles'
  )
ORDER BY table_name, ordinal_position;

-- B) Add a nullable or defaulted column safely inside a transaction
BEGIN;
ALTER TABLE public.customers
    ADD COLUMN IF NOT EXISTS risk_tier TEXT DEFAULT 'STANDARD',
    ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ;
-- Verify new columns before committing (change ROLLBACK to COMMIT to persist):
ROLLBACK;

-- C) Add a CHECK constraint without blocking concurrent reads (NOT VALID -> VALIDATE)
-- ALTER TABLE public.customers
--     ADD CONSTRAINT customers_risk_tier_chk
--     CHECK (risk_tier IN ('LOW', 'STANDARD', 'HIGH', 'VIP')) NOT VALID;
-- ALTER TABLE public.customers VALIDATE CONSTRAINT customers_risk_tier_chk;

-- D) Add a supporting B-tree index for fast dashboard/operator lookups
-- CREATE INDEX IF NOT EXISTS idx_accounts_status_product
--     ON public.accounts (account_status_code, product);
"""

DEFAULT_MACROS: tuple[tuple[int, str, str], ...] = (
    (
        1,
        "1. Public Tables & Row Sizes",
        (
            "SELECT c.relname AS table_name, GREATEST(c.reltuples::bigint, 0) AS approx_rows, "
            "pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size "
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' AND c.relkind = 'r' "
            "ORDER BY pg_total_relation_size(c.oid) DESC, c.relname;"
        ),
    ),
    (
        2,
        "2. Inspect Table Columns (public)",
        (
            "SELECT table_name, ordinal_position, column_name, data_type, is_nullable, column_default "
            "FROM information_schema.columns WHERE table_schema = 'public' "
            "ORDER BY table_name, ordinal_position;"
        ),
    ),
    (
        3,
        "3. Top Open Accounts (CHF)",
        (
            "SELECT a.account_id, a.owner_customer_id, c.customer_type, a.product, "
            "a.credit_limit_chf, a.payment_history "
            "FROM public.accounts_chf a "
            "JOIN public.customers c ON c.customer_id = a.owner_customer_id "
            "WHERE a.account_status_code = 'OPEN' "
            "ORDER BY a.credit_limit_chf DESC NULLS LAST LIMIT 50;"
        ),
    ),
    (
        4,
        "4. Active Fraud & Risk Alerts",
        (
            "SELECT alert_id, to_timestamp(ts_ms / 1000.0) AS raised_at, account_id, "
            "alert_type, severity, scenario, summary "
            "FROM public.alert_cases ORDER BY ts_ms DESC LIMIT 50;"
        ),
    ),
    (
        5,
        "5. Pending Authorizations & Clearing Batches",
        (
            "SELECT auth_id, account_id, amount_chf, currency, merchant_name, mcc, status, sim_date "
            "FROM public.authorized_transactions ORDER BY ts_ms DESC LIMIT 50;"
        ),
    ),
    (
        6,
        "6. Safe ALTER TABLE Add Column Template",
        (
            "BEGIN;\n"
            "ALTER TABLE public.accounts\n"
            "    ADD COLUMN IF NOT EXISTS operator_note TEXT;\n"
            "-- Replace ROLLBACK with COMMIT when ready to persist:\n"
            "ROLLBACK;"
        ),
    ),
)

DEFAULT_PREFERENCES: tuple[tuple[str, str, str, str], ...] = (
    ("misc", "user_interface", "save_app_state", "True"),
    ("misc", "user_interface", "theme", "dark"),
    ("browser", "display", "show_column_datatype", "True"),
    ("browser", "display", "auto_expand_sole_children", "True"),
    ("sqleditor", "Options", "auto_commit", "True"),
    ("sqleditor", "Options", "table_view_data_by_pk", "True"),
    ("sqleditor", "auto_completion", "autocomplete_on_key_press", "True"),
    ("sqleditor", "Results_grid", "column_data_auto_resize", "by_data"),
)


def _build_fernet(con: sqlite3.Connection) -> Fernet | None:
    row = con.execute("SELECT value FROM keys WHERE name = 'SECRET_KEY'").fetchone()
    if not row or not row[0]:
        return None
    raw = row[0].encode("utf-8") if isinstance(row[0], str) else bytes(row[0])
    try:
        return Fernet(raw)
    except ValueError:
        return Fernet(base64.urlsafe_b64encode(hashlib.sha256(raw).digest()))


def _query_postgres_oids(db: str, user: str, pgpass_path: pathlib.Path) -> tuple[int | None, int | None]:
    try:
        conninfo = f"host=db port=5432 dbname={db} user={user} passfile={pgpass_path}"
        with psycopg.connect(conninfo, connect_timeout=5) as pg:
            did_row = pg.execute("SELECT oid::int FROM pg_database WHERE datname = %s", (db,)).fetchone()
            scid_row = pg.execute(
                "SELECT oid::int FROM pg_namespace WHERE nspname = 'public'"
            ).fetchone()
            return (
                int(did_row[0]) if did_row else None,
                int(scid_row[0]) if scid_row else None,
            )
    except (psycopg.Error, OSError, ValueError):
        return None, None


def _build_query_tool_tab(
    *,
    trans_id: int,
    gid: int,
    sid: int,
    did: int,
    db: str,
    user: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    qt_title = f"{db}/{user}@Hackathon PostgreSQL 17"
    selected_node_info = {
        "server_group": {"_id": gid, "_type": "server_group", "label": "Servers"},
        "server": {
            "_id": sid,
            "_type": "server",
            "label": "Hackathon PostgreSQL 17",
            "server_type": "pg",
            "username": user,
        },
        "database": {"_id": did, "_type": "database", "_label": db, "label": db},
    }
    tool_url = (
        f"/sqleditor/panel/{trans_id}?is_query_tool=true"
        f"&sgid={gid}&sid={sid}&did={did}&database_name={db}"
    )
    tab_obj: dict[str, Any] = {
        "id": f"id-query-tool_{trans_id}",
        "metaData": {
            "toolUrl": tool_url,
            "formParams": {
                "title": qt_title,
                "selectedNodeInfo": json.dumps(selected_node_info),
            },
            "tabParams": {
                "title": qt_title,
                "icon": "icon-query_tool",
                "tooltip": f"Query Tool - {qt_title}",
                "renamable": True,
                "server_id": sid,
                "workSpace": "default_workspace",
            },
            "restore": True,
        },
    }
    connection_info: dict[str, Any] = {
        "connection_list": [
            {
                "sgid": gid,
                "sid": sid,
                "did": did,
                "user": user,
                "role": None,
                "title": qt_title,
                "fgcolor": None,
                "bgcolor": None,
                "conn_title": qt_title,
                "server_name": "Hackathon PostgreSQL 17",
                "database_name": db,
                "is_selected": True,
            }
        ],
        "open_file_name": None,
        "is_editor_dirty": True,
        "toolbar_options": {"auto_commit": True, "auto_rollback": False},
    }
    return tab_obj, connection_info


def _inject_query_tool_into_layout(existing_layout_raw: str | None, tab_obj: dict[str, Any]) -> str:
    default_layout: dict[str, Any] = {
        "dockbox": {
            "id": "+2",
            "size": 200,
            "mode": "horizontal",
            "children": [
                {
                    "id": "+3",
                    "size": 22,
                    "tabs": [{"id": "id-object-explorer"}],
                    "group": "object-explorer",
                    "activeId": "id-object-explorer",
                },
                {
                    "id": "id-main",
                    "size": 78,
                    "tabs": [
                        {"id": "id-dashboard"},
                        {"id": "id-properties"},
                        {"id": "id-sql"},
                        {"id": "id-statistics"},
                        {"id": "id-dependencies"},
                        {"id": "id-dependents"},
                        {"id": "id-processes"},
                        tab_obj,
                    ],
                    "group": "playground",
                    "activeId": tab_obj["id"],
                    "panelLock": {"panelStyle": "playground"},
                },
            ],
        },
        "floatbox": {"id": "+4", "size": 1, "mode": "float", "children": []},
        "windowbox": {"id": "+5", "size": 1, "mode": "window", "children": []},
        "maxbox": {"id": "+6", "size": 1, "mode": "maximize", "children": []},
    }
    if not existing_layout_raw:
        return json.dumps(default_layout)
    try:
        parsed = json.loads(existing_layout_raw)
    except ValueError:
        return json.dumps(default_layout)

    def _attach(box: dict[str, Any]) -> bool:
        for child in box.get("children", []):
            if child.get("group") == "playground" or child.get("id") == "id-main":
                tabs = child.setdefault("tabs", [])
                if not any(str(t.get("id", "")).startswith("id-query-tool_") for t in tabs):
                    tabs.append(tab_obj)
                    child["activeId"] = tab_obj["id"]
                return True
            if "children" in child and _attach(child):
                return True
        return False

    if not _attach(parsed.get("dockbox", {})):
        return json.dumps(default_layout)
    return json.dumps(parsed)


def main() -> None:
    pw = (
        os.environ.get("PGADMIN_DEFAULT_PASSWORD")
        or os.environ.get("INSPECTOR_DEV_PASSWORD")
        or os.environ["POSTGRES_PASSWORD"]
    )
    os.environ["PGADMIN_DEFAULT_PASSWORD"] = pw
    os.environ["PGADMIN_CONFIG_MASTER_PASSWORD_REQUIRED"] = "False"

    ws_sec = hmac.new(
        os.environ["INTERNAL_BPMN_TOKEN"].encode("utf-8"),
        b"hackathon-pgadmin-webserver-v1",
        hashlib.sha256,
    ).hexdigest()
    os.environ["PGADMIN_CONFIG_WEBSERVER_SHARED_SECRET"] = repr(ws_sec)

    dom = os.environ.get("PGADMIN_SESSION_COOKIE_DOMAIN", "").strip() or "naumann.cloud"
    os.environ["PGADMIN_CONFIG_SESSION_COOKIE_DOMAIN"] = repr(dom)

    sso_users = (f"operator@{dom}", f"admin@{dom}")
    db = os.environ.get("POSTGRES_DB", "hackathon")
    user = os.environ.get("POSTGRES_USER", "hackathon")
    esc_pw = os.environ["POSTGRES_PASSWORD"].replace("\\", "\\\\").replace(":", "\\:")
    pgpass = f"db:5432:*:{user}:{esc_pw}\n"

    tmp_pgpass = pathlib.Path("/tmp/pgpass")
    tmp_pgpass.write_text(pgpass, encoding="utf-8")
    tmp_pgpass.chmod(0o600)

    for u in sso_users:
        user_dir = pathlib.Path("/var/lib/pgadmin/storage") / u.replace("@", "_")
        user_dir.mkdir(parents=True, exist_ok=True)
        user_pgpass = user_dir / ".pgpass"
        user_pgpass.write_text(pgpass, encoding="utf-8")
        user_pgpass.chmod(0o600)
        (user_dir / "01_operator_workbench.sql").write_text(OPERATOR_WORKBENCH_SQL, encoding="utf-8")
        (user_dir / "02_schema_ddl_templates.sql").write_text(
            SCHEMA_DDL_TEMPLATES_SQL, encoding="utf-8"
        )

    srv_file = pathlib.Path("/tmp/servers.json")
    srv_file.write_text(
        json.dumps(
            {
                "Servers": {
                    "1": {
                        "Name": "Hackathon PostgreSQL 17",
                        "Group": "Servers",
                        "Host": "db",
                        "Port": 5432,
                        "MaintenanceDB": db,
                        "Username": user,
                        "SSLMode": "prefer",
                        "PassFile": "/.pgpass",
                        "Comment": "Hackathon PostgreSQL 17 (public, flowable, inspector schemas)",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    bootstrap_distro = pathlib.Path("/tmp/pgadmin_bootstrap_distro.py")
    bootstrap_distro.write_text(
        "LOG_FILE = '/dev/null'\n"
        "MASTER_PASSWORD_REQUIRED = False\n"
        "CHECK_EMAIL_DELIVERABILITY = False\n"
        "SERVER_MODE = True\n"
        "AUTHENTICATION_SOURCES = ['webserver']\n",
        encoding="utf-8",
    )
    sub_env = dict(os.environ)
    sub_env["CONFIG_DISTRO_FILE_PATH"] = str(bootstrap_distro)

    db_file = pathlib.Path("/var/lib/pgadmin/pgadmin4.db")
    if not db_file.exists():
        init_env = dict(sub_env)
        init_env["PGADMIN_SETUP_EMAIL"] = os.environ["PGADMIN_DEFAULT_EMAIL"]
        init_env["PGADMIN_SETUP_PASSWORD"] = pw
        subprocess.run(
            ["/venv/bin/python3", "/pgadmin4/run_pgadmin.py"],
            cwd="/pgadmin4",
            env=init_env,
            check=True,
        )

    with sqlite3.connect(str(db_file)) as con:
        missing_users = [
            u
            for u in sso_users
            if con.execute(
                "SELECT s.id FROM server s "
                "JOIN servergroup g ON s.servergroup_id = g.id "
                "JOIN user usr ON s.user_id = usr.id "
                "WHERE usr.username = ? AND usr.auth_source = 'webserver' "
                "AND g.name = 'Servers' AND s.name = 'Hackathon PostgreSQL 17' "
                "AND s.host = 'db' AND s.maintenance_db = ? AND s.username = ?",
                (u, db, user),
            ).fetchone()
            is None
        ]

    for u in missing_users:
        subprocess.run(
            [
                "/venv/bin/python3",
                "/pgadmin4/setup.py",
                "add-external-user",
                u,
                "--auth-source",
                "webserver",
                "--email",
                u,
                "--admin",
            ],
            cwd="/pgadmin4",
            env=sub_env,
            check=False,
        )
        subprocess.run(
            [
                "/venv/bin/python3",
                "/pgadmin4/setup.py",
                "load-servers",
                str(srv_file),
                "--user",
                u,
                "--auth-source",
                "webserver",
                "--replace",
            ],
            cwd="/pgadmin4",
            env=sub_env,
            check=True,
        )

    did, scid = _query_postgres_oids(db, user, tmp_pgpass)

    with sqlite3.connect(str(db_file)) as con:
        con.execute(
            "DELETE FROM server WHERE servergroup_id IN "
            "(SELECT id FROM servergroup WHERE name = 'Hackathon')"
        )
        con.execute(
            "DELETE FROM servergroup WHERE name = 'Hackathon' "
            "AND id NOT IN (SELECT DISTINCT servergroup_id FROM server)"
        )
        fernet = _build_fernet(con)
        encrypted_workbench_hex = (
            fernet.encrypt(json.dumps(OPERATOR_WORKBENCH_SQL).encode("utf-8")).hex()
            if fernet is not None
            else ""
        )

        pref_ids: dict[tuple[str, str, str], int] = {}
        for mod_name, cat_name, pref_name, _val in DEFAULT_PREFERENCES:
            prow = con.execute(
                "SELECT p.id FROM preferences p "
                "JOIN preference_category c ON p.cid = c.id "
                "JOIN module_preference m ON c.mid = m.id "
                "WHERE m.name = ? AND c.name = ? AND p.name = ?",
                (mod_name, cat_name, pref_name),
            ).fetchone()
            if prow is not None:
                pref_ids[(mod_name, cat_name, pref_name)] = int(prow[0])

        for u in sso_users:
            info = con.execute(
                "SELECT usr.id, g.id, s.id FROM server s "
                "JOIN servergroup g ON s.servergroup_id = g.id "
                "JOIN user usr ON s.user_id = usr.id "
                "WHERE usr.username = ? AND usr.auth_source = 'webserver' "
                "AND g.name = 'Servers' AND s.name = 'Hackathon PostgreSQL 17'",
                (u,),
            ).fetchone()
            if info is None:
                continue
            uid, gid, sid = int(info[0]), int(info[1]), int(info[2])

            # 1. Seed Query Tool & Browser preferences (without overwriting user edits)
            for mod_name, cat_name, pref_name, pref_val in DEFAULT_PREFERENCES:
                pid = pref_ids.get((mod_name, cat_name, pref_name))
                if pid is not None:
                    con.execute(
                        "INSERT OR IGNORE INTO user_preferences (pid, uid, value) VALUES (?, ?, ?)",
                        (pid, uid, pref_val),
                    )

            # 2. Seed Ctrl+1..Ctrl+6 Query Tool SQL Macros (user_macros)
            for mid, macro_name, macro_sql in DEFAULT_MACROS:
                existing_macro = con.execute(
                    "SELECT id FROM user_macros WHERE uid = ? AND mid = ?",
                    (uid, mid),
                ).fetchone()
                if existing_macro is None:
                    con.execute(
                        "INSERT INTO user_macros (mid, uid, name, sql) VALUES (?, ?, ?, ?)",
                        (mid, uid, macro_name, macro_sql),
                    )

            # 3. Seed Object Explorer tree state (pre-select hackathon DB & expand public tables)
            if did is not None and scid is not None:
                tree_path = (
                    f"browser,server_group_{gid},server_{sid},coll-database_{sid},"
                    f"database_{did},coll-schema_{did},schema_{scid},coll-table_{scid}"
                )
                tree_payload = {
                    str(sid): {
                        "paths": [tree_path],
                        "selected": {
                            f"server_{sid}": f"database_{did}",
                            f"database_{did}": f"coll-table_{scid}",
                        },
                        "conn_status": {f"database_{did}": 1},
                        "is_opened": {f"database_{did}": 1},
                    }
                }
            else:
                tree_payload = {
                    str(sid): {
                        "paths": [f"browser,server_group_{gid},server_{sid}"],
                        "selected": {},
                        "conn_status": {},
                        "is_opened": {},
                    }
                }
            default_tree = json.dumps(tree_payload)
            cur_tree = con.execute(
                "SELECT value FROM setting WHERE user_id = ? AND setting = 'browser_tree_state'",
                (uid,),
            ).fetchone()
            target_marker = (
                f"database_{did}" if did is not None else f"server_group_{gid},server_{sid}"
            )
            if cur_tree is None:
                con.execute(
                    "INSERT INTO setting (user_id, setting, value) "
                    "VALUES (?, 'browser_tree_state', ?)",
                    (uid, default_tree),
                )
            elif target_marker not in (cur_tree[0] or ""):
                con.execute(
                    "UPDATE setting SET value = ? "
                    "WHERE user_id = ? AND setting = 'browser_tree_state'",
                    (default_tree, uid),
                )

            # 4. Pre-open & pre-connect Query Tool tab in Browser/Layout + application_state
            if did is not None and encrypted_workbench_hex:
                trans_id = 900000 + uid
                tab_obj, conn_info = _build_query_tool_tab(
                    trans_id=trans_id,
                    gid=gid,
                    sid=sid,
                    did=did,
                    db=db,
                    user=user,
                )
                has_app_state = con.execute(
                    "SELECT 1 FROM application_state WHERE uid = ?",
                    (uid,),
                ).fetchone()
                if has_app_state is None:
                    con.execute(
                        "INSERT INTO application_state (uid, id, connection_info, tool_data) "
                        "VALUES (?, ?, ?, ?)",
                        (uid, trans_id, json.dumps(conn_info), encrypted_workbench_hex),
                    )
                cur_layout = con.execute(
                    "SELECT value FROM setting WHERE user_id = ? AND setting = 'Browser/Layout'",
                    (uid,),
                ).fetchone()
                if cur_layout is None:
                    con.execute(
                        "INSERT INTO setting (user_id, setting, value) "
                        "VALUES (?, 'Browser/Layout', ?)",
                        (uid, _inject_query_tool_into_layout(None, tab_obj)),
                    )
                elif "id-query-tool_" not in (cur_layout[0] or ""):
                    con.execute(
                        "UPDATE setting SET value = ? "
                        "WHERE user_id = ? AND setting = 'Browser/Layout'",
                        (_inject_query_tool_into_layout(cur_layout[0], tab_obj), uid),
                    )

        con.commit()

    os.execv("/entrypoint.sh", ["/entrypoint.sh"])


if __name__ == "__main__":
    main()

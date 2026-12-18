"""Session authentication & RBAC backed by Process Inspector (/api/me).

Reuses Process Inspector's user base (`viewer`, `responder`, `operator`, `admin`) so
a single login authenticates both the Hackathon Dashboard and Process Inspector without
maintaining a duplicate credential store.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from contextlib import suppress
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from typing import Any

import httpx

SESSION_COOKIE_NAME = "hackathon_session"
PGADMIN_SSO_COOKIE_NAME = "hackathon_sso"
PGADMIN_SESSION_COOKIE_NAME = "pga4_session"
INSPECTOR_SESSION_COOKIE_NAME = "JSESSIONID"
DEFAULT_SESSION_TTL_S = 12 * 3600


def derive_pgadmin_webserver_secret(secret_seed: str) -> str:
    """Derive deterministic 64-hex-char shared secret for pgAdmin WEBSERVER_SHARED_SECRET."""
    return hmac.new(
        secret_seed.encode("utf-8"),
        b"hackathon-pgadmin-webserver-v1",
        hashlib.sha256,
    ).hexdigest()


def _extract_set_cookie_value(headers: httpx.Headers, cookie_name: str) -> str:
    """Parse cookie value directly from raw Set-Cookie headers (survives cross-host Domain= mismatch)."""
    jar = SimpleCookie()
    for raw in headers.get_list("set-cookie"):
        with suppress(CookieError):
            jar.load(raw)
        if cookie_name in jar and jar[cookie_name].value:
            return str(jar[cookie_name].value)
    return ""


def shared_cookie_domain(host_a: str, host_b: str) -> str | None:
    """Return common registrable parent domain (>= 2 labels) for two hostnames, else None."""
    clean_a = host_a.strip().lower().split(":", 1)[0].rstrip(".")
    clean_b = host_b.strip().lower().split(":", 1)[0].rstrip(".")
    if not clean_a or not clean_b or clean_a == "localhost" or clean_b == "localhost":
        return None
    parts_a = clean_a.split(".")
    parts_b = clean_b.split(".")
    # Reject raw IPv4 addresses
    if all(p.isdigit() for p in parts_a) or all(p.isdigit() for p in parts_b):
        return None
    common: list[str] = []
    for pa, pb in zip(reversed(parts_a), reversed(parts_b), strict=False):
        if pa != pb:
            break
        common.append(pa)
    if len(common) < 2:
        return None
    return ".".join(reversed(common))

ROLE_RANK: dict[str, int] = {
    "VIEWER": 1,
    "RESPONDER": 2,
    "OPERATOR": 3,
    "ADMIN": 4,
}

# Mirrors x3kcl/process-inspector SecurityConfig devUsers ladder when INSPECTOR_URL is absent (tests/local).
DEV_LADDER_ROLES: dict[str, str] = {
    "viewer": "VIEWER",
    "responder": "RESPONDER",
    "operator": "OPERATOR",
    "admin": "ADMIN",
    "presenter": "OPERATOR",
}

ROLE_GROUPS: dict[str, tuple[str, ...]] = {
    "VIEWER": ("viewers",),
    "RESPONDER": ("viewers", "responders"),
    "OPERATOR": ("viewers", "responders", "operators"),
    "ADMIN": ("viewers", "responders", "operators", "admins"),
}


def role_at_least(role: str, required: str) -> bool:
    return ROLE_RANK.get(role.upper(), 0) >= ROLE_RANK.get(required.upper(), 99)


@dataclass(frozen=True, slots=True)
class AuthUser:
    username: str
    role: str
    groups: tuple[str, ...]
    source: str  # "process-inspector" | "dev-ladder" | "admin-token"
    exp_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "username": self.username,
            "role": self.role,
            "groups": list(self.groups),
            "source": self.source,
            "can_present": role_at_least(self.role, "OPERATOR"),
            "can_work_tasks": role_at_least(self.role, "RESPONDER"),
            "exp_ts": self.exp_ts,
        }


class AuthService:
    """Authenticates credentials via Process Inspector BFF (/api/me) and signs session cookies."""

    def __init__(
        self,
        *,
        inspector_url: str = "",
        session_secret: str = "",
        dev_password: str = "",
        session_ttl_s: int = DEFAULT_SESSION_TTL_S,
        timeout_s: float = 5.0,
    ) -> None:
        self._inspector_url = inspector_url.rstrip("/")
        self._secret = (session_secret or secrets.token_hex(32)).encode("utf-8")
        self._dev_password = dev_password
        self._ttl_s = max(60, int(session_ttl_s))
        self._timeout_s = timeout_s

    @property
    def inspector_url(self) -> str:
        return self._inspector_url

    def _sign(self, payload_b64: str) -> str:
        return hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()

    def issue_session_cookie(self, user: AuthUser) -> str:
        raw = json.dumps(
            {
                "u": user.username,
                "r": user.role,
                "s": user.source,
                "e": user.exp_ts,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = self._sign(b64)
        return f"{b64}.{sig}"

    def verify_session_cookie(self, token: str | None) -> AuthUser | None:
        if not token or "." not in token:
            return None
        b64, sig = token.rsplit(".", 1)
        expected = self._sign(b64)
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            padded = b64 + "=" * (-len(b64) % 4)
            data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
            exp = int(data["e"])
            if exp < int(time.time()):
                return None
            username = str(data["u"]).strip().lower()
            role = str(data["r"]).strip().upper()
            if not username or role not in ROLE_RANK:
                return None
            return AuthUser(
                username=username,
                role=role,
                groups=ROLE_GROUPS[role],
                source=str(data.get("s") or "process-inspector"),
                exp_ts=exp,
            )
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None

    async def authenticate(self, username: str, password: str) -> AuthUser | None:
        user, _jsid = await self.authenticate_with_session(username, password)
        return user

    async def authenticate_with_session(
        self, username: str, password: str
    ) -> tuple[AuthUser | None, str]:
        """Authenticate credentials and return ``(AuthUser, inspector_jsessionid)`` for SSO."""
        uname = username.strip().lower()
        if not uname or not password:
            return None, ""
        exp_ts = int(time.time()) + self._ttl_s

        # 1. Primary path: delegate credential verification to Process Inspector BFF (/api/me)
        if self._inspector_url:
            try:
                async with httpx.AsyncClient(
                    base_url=self._inspector_url,
                    auth=httpx.BasicAuth(uname, password),
                    timeout=httpx.Timeout(self._timeout_s),
                ) as client:
                    resp = await client.get("/api/me")
                if resp.status_code == 200:
                    me = resp.json()
                    role = str(me.get("role") or me.get("highestRole") or "VIEWER").strip().upper()
                    if role not in ROLE_RANK:
                        role = "VIEWER"
                    resolved_user = str(me.get("username") or uname).strip().lower()
                    jsid = str(
                        resp.cookies.get(INSPECTOR_SESSION_COOKIE_NAME)
                        or _extract_set_cookie_value(resp.headers, INSPECTOR_SESSION_COOKIE_NAME)
                        or ""
                    )
                    return (
                        AuthUser(
                            username=resolved_user,
                            role=role,
                            groups=ROLE_GROUPS[role],
                            source="process-inspector",
                            exp_ts=exp_ts,
                        ),
                        jsid,
                    )
                if resp.status_code in (401, 403):
                    # Also allow `presenter` alias to map to `operator` on Process Inspector
                    if uname == "presenter":
                        return await self.authenticate_with_session("operator", password)
                    return None, ""
            except httpx.HTTPError:
                # Fall through to dev-ladder fallback ONLY when explicitly configured
                pass

        # 2. Fallback for local/unit tests when INSPECTOR_URL is absent or dev_password configured
        if (
            self._dev_password
            and uname in DEV_LADDER_ROLES
            and hmac.compare_digest(password.encode("utf-8"), self._dev_password.encode("utf-8"))
        ):
            role = DEV_LADDER_ROLES[uname]
            return (
                AuthUser(
                    username=uname,
                    role=role,
                    groups=ROLE_GROUPS[role],
                    source="dev-ladder",
                    exp_ts=exp_ts,
                ),
                "",
            )
        return None, ""

    async def logout_inspector_session(self, jsessionid: str) -> None:
        """Best-effort server-side Spring logout on Process Inspector BFF."""
        if not self._inspector_url or not jsessionid.strip():
            return
        try:
            async with httpx.AsyncClient(
                base_url=self._inspector_url,
                cookies={INSPECTOR_SESSION_COOKIE_NAME: jsessionid.strip()},
                timeout=httpx.Timeout(self._timeout_s),
            ) as client:
                me_resp = await client.get("/api/me")
                xsrf = me_resp.cookies.get("XSRF-TOKEN") or client.cookies.get("XSRF-TOKEN")
                headers = {"X-XSRF-TOKEN": xsrf} if xsrf else {}
                await client.post("/logout", headers=headers)
        except httpx.HTTPError:
            pass

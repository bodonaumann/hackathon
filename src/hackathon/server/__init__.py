"""Live Starlette API, PG LISTEN/NOTIFY SSE hub, and runtime lifecycle."""

from hackathon.server.app import (
    MAX_CONTROL_BODY_BYTES,
    MAX_INGEST_BODY_BYTES,
    MAX_INGEST_EVENTS,
    build_app_from_env,
    create_app,
)
from hackathon.server.runtime import LiveRuntime, ServerConfig
from hackathon.server.sse import (
    DEFAULT_CLIENT_QUEUE_SIZE,
    DEFAULT_KEEPALIVE_S,
    DEFAULT_MAX_SSE_CLIENTS,
    DEFAULT_REPLAY_CAP,
    SSE_HEADERS,
    SseHub,
)

MAX_SSE_CLIENTS = DEFAULT_MAX_SSE_CLIENTS

__all__ = [
    "DEFAULT_CLIENT_QUEUE_SIZE",
    "DEFAULT_KEEPALIVE_S",
    "DEFAULT_MAX_SSE_CLIENTS",
    "DEFAULT_REPLAY_CAP",
    "MAX_CONTROL_BODY_BYTES",
    "MAX_INGEST_BODY_BYTES",
    "MAX_INGEST_EVENTS",
    "MAX_SSE_CLIENTS",
    "SSE_HEADERS",
    "LiveRuntime",
    "ServerConfig",
    "SseHub",
    "build_app_from_env",
    "create_app",
]

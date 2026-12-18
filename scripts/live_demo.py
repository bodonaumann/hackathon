"""Serve a synthetic report alongside a local, read-only demo stream."""

import argparse
import secrets
from pathlib import Path

import uvicorn
from starlette.responses import FileResponse

from hackathon.server import ServerConfig, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dashboard", type=Path)
    args = parser.parse_args()
    if not args.dashboard.is_file() or args.dashboard.suffix != ".html":
        parser.error("Expected a generated synthetic dashboard HTML file")
    app = create_app(
        config=ServerConfig(demo_generator_enabled=True, session_secret=secrets.token_hex(32)),
        local_synthetic_review=True,
    )

    async def home(request):
        return FileResponse(args.dashboard, headers={"Cache-Control": "no-store"})

    app.add_route("/", home, methods=["GET"])
    uvicorn.run(app, host="127.0.0.1", port=8766, access_log=False)


if __name__ == "__main__":
    main()

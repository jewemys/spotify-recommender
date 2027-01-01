"""Native desktop wrapper for the Spotify Aero Adaptive Playlist Recommender.

Starts the FastAPI Uvicorn server on a free local port in a background daemon
thread and opens a native desktop window via pywebview.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

import uvicorn
import webview

from app.main import app


def _wait_for_server(url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    health_url = f"{url}/api/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.15)
    raise RuntimeError(f"Timed out waiting for local server at {health_url}")


def main() -> None:
    import os

    has_id = bool(os.getenv("SPOTIFY_CLIENT_ID", "").strip())
    redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI", "").strip()
    print(
        f"[Desktop] Spotify OAuth: SPOTIFY_CLIENT_ID {'loaded' if has_id else 'not found'} in .env"
    )
    print(f"[Desktop] Spotify redirect_uri: {redirect_uri!r}")
    host = "127.0.0.1"
    port = 8000
    url = f"http://{host}:{port}"

    config = uvicorn.Config(app=app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    _wait_for_server(url)

    webview.create_window(
        "Spotify Aero Recommender",
        url,
        width=1100,
        height=780,
        min_size=(420, 600),
    )
    webview.start()
    server.should_exit = True


if __name__ == "__main__":
    main()

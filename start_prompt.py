import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests


BACKEND_URL = "http://34.217.97.152:8000"
WS_BACKEND_URL = "http://34.217.97.152:7000"


def is_local_backend(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").strip().lower()
        return host in {"127.0.0.1", "localhost"}
    except Exception:
        return False


def backend_is_reachable(base_url: str) -> bool:
    try:
        response = requests.get(f"{base_url}/api/health", timeout=2)
        return response.ok
    except Exception:
        return False


def start_backend_process(base_dir: Path):
    project_root = base_dir.parent
    manage_py = project_root / "manage.py"
    parsed = urlparse(BACKEND_URL)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    return subprocess.Popen(
        [sys.executable, str(manage_py), "runserver", f"{host}:{port}"],
        cwd=str(project_root),
    )


def main():
    base_dir = Path(__file__).resolve().parent
    backend_process = None
    backend_started_here = False

    if not backend_is_reachable(BACKEND_URL):
        if is_local_backend(BACKEND_URL):
            backend_process = start_backend_process(base_dir)
            backend_started_here = True

    try:
        client_script = base_dir / "client.py"
        subprocess.run(
            [
                sys.executable,
                str(client_script),
                "--backend-url",
                BACKEND_URL,
                "--ws-backend-url",
                WS_BACKEND_URL,
            ],
            cwd=str(base_dir),
            check=False,
        )
    finally:
        if backend_started_here and backend_process is not None:
            backend_process.terminate()


if __name__ == "__main__":
    main()

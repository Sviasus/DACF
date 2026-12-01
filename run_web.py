"""
Lanzador unificado para CardioFetal Web (desarrollo local y despliegue cloud).

- Local por defecto: `http://127.0.0.1:8000`
- Cloud / Docker / Hugging Face Spaces (`PORT` o `SPACE_ID` definidos): `0.0.0.0` y `7860` (o `$PORT`)
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import uvicorn

DACF_ROOT = Path(__file__).resolve().parent
if str(DACF_ROOT) not in sys.path:
    sys.path.insert(0, str(DACF_ROOT))


def resolve_host_and_port() -> tuple[str, int]:
    in_cloud = bool(
        os.environ.get("PORT")
        or os.environ.get("SPACE_ID")
        or os.environ.get("DOCKER_CONTAINER")
    )
    default_host = "0.0.0.0" if in_cloud else "127.0.0.1"
    default_port = 7860 if (os.environ.get("SPACE_ID") or os.environ.get("DOCKER_CONTAINER")) else 8000

    host = os.environ.get("HOST", default_host).strip() or default_host
    raw_port = os.environ.get("PORT", str(default_port)).strip()
    try:
        port = int(raw_port)
    except ValueError:
        port = default_port
    return host, port


def main() -> None:
    host, port = resolve_host_and_port()
    reload_flag = os.environ.get("RELOAD", "0").strip().lower() in ("1", "true", "yes")
    uvicorn.run(
        "web.backend.server:app",
        app_dir=str(DACF_ROOT),
        host=host,
        port=port,
        reload=reload_flag,
        log_level="info",
    )


if __name__ == "__main__":
    main()

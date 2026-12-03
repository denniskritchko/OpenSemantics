"""Client for the circuit-tracer worker (scripts/tracer_worker.py), which builds graphs on request."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

TRACER_URL = os.environ.get("OPENSEMANTICS_TRACER_URL", "http://127.0.0.1:8042")
# Generous: one graph takes ~40 s on an M-series Mac, and requests queue behind each other.
TRACE_TIMEOUT = 900


class TracerError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def status() -> dict:
    """Worker health: {"running": False} if it isn't reachable."""
    try:
        return {"running": True, **_request("GET", "/health", timeout=2)}
    except TracerError:
        return {"running": False, "ready": False, "busy": False}


def trace(prompt: str, slug: str, target: str | None) -> dict:
    """Build a graph for `prompt` (explaining `target`, if given) and write it as `slug`."""
    return _request("POST", "/trace", {"prompt": prompt, "slug": slug, "target": target}, TRACE_TIMEOUT)


def _request(method: str, path: str, body: dict | None = None, timeout: float = 10) -> dict:
    request = urllib.request.Request(
        TRACER_URL + path,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        try:
            message = json.load(e).get("error", e.reason)
        except ValueError:
            message = e.reason
        # Worker crashes surface as 502 (bad gateway); its 400s and 503 ("loading") pass through.
        raise TracerError(502 if e.code >= 500 and e.code != 503 else e.code, message)
    except TimeoutError:
        raise TracerError(504, f"The circuit-tracer worker didn't answer within {timeout:.0f} s.")
    except (urllib.error.URLError, OSError):
        raise TracerError(
            503, "The circuit-tracer worker isn't running. Start it with scripts/tracer_worker.sh."
        )

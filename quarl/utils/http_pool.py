"""Keep-alive HTTP sessions for the memory server (2026-11-17).

``requests.post`` opens a new TCP connection per call: one hour of a training run logged 1,142
"Starting new HTTP connection" lines for the trainer's memory-server calls alone, and every solver
search pays the same handshake. One pooled ``requests.Session`` per thread reuses the connection.
A session is per thread because ``requests.Session`` is not documented as thread-safe and both
callers run inside thread pools. Only failed CONNECTS are retried: a request that reached the server
is never sent twice, so a /write or /commit cannot be applied two times.
"""
import threading

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_local = threading.local()


def pooled_session() -> requests.Session:
    """This thread's keep-alive session (created on first use)."""
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=4, pool_maxsize=4,
            max_retries=Retry(total=None, connect=2, read=0, status=0, other=0, redirect=0,
                              backoff_factor=0.2, allowed_methods=None),
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _local.session = session
    return session

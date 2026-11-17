"""Keep-alive HTTP sessions for the memory server (2026-11-17).

``requests.post`` opens a new TCP connection per call: one hour of a training run logged 1,142
"Starting new HTTP connection" lines for the trainer's memory-server calls alone, and every solver
search pays the same handshake. One pooled ``requests.Session`` per thread reuses the connection.
A session is per thread because ``requests.Session`` is not documented as thread-safe and both
callers run inside thread pools.

Only READ-ONLY endpoints (search, dump, status) use the kept-alive connection. The server closes an
idle connection after a few seconds, and a request sent on it at that moment dies with "Connection
reset by peer": that killed a run in its second step (all_r3, 2026-11-17 15:59 UTC, one /search out of
~100k). A read is safe to send again, so ``memory_request`` repeats it once on a new connection.
Endpoints that change the store (write, commit, reset, ...) open their own connection per call, as
before pooling, so a request that may have reached the server is never sent twice.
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


READ_ONLY_ENDPOINTS = frozenset({"search", "dump", "status"})


def memory_request(endpoint: str, url: str, payload=None, timeout=None, method: str = "post"):
    """Send one memory-server request; see the module docstring for which connection it uses."""
    kwargs = {"timeout": timeout}
    if method == "post":
        kwargs["json"] = payload
    if endpoint not in READ_ONLY_ENDPOINTS:
        return getattr(requests, method)(url, **kwargs)
    try:
        return getattr(pooled_session(), method)(url, **kwargs)
    except requests.ConnectionError:
        # The dead connection has been dropped from the pool; this attempt opens a new one.
        return getattr(pooled_session(), method)(url, **kwargs)

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unix-domain-socket (UDS) serving mode for llm-kit — the local sidecar.

This is the SECOND of the charter's three unified-deployment surfaces (embedded
LLMKit facade; this local UDS sidecar; remote authenticated HTTP). It serves the
EXACT same :class:`~llmkit.http.API` HTTP handling over an
``AF_UNIX`` socket, so the wire contract — routes, the v2 request/response
envelopes, optional bearer auth, the completion semaphore, the handshake — is
byte-identical to the TCP path. It exists so MagicELISP (``llmkitd``) can talk to
a single canonical core over a local socket with no TCP port.

AUTH-BY-FILE-PERMISSIONS
------------------------
A UDS has no network exposure: the OS file permissions on the socket path ARE the
local authorization story. The socket is created ``0o600`` (owner-only
read/write), so only the owning user can connect. We set a restrictive ``umask``
around ``bind()`` (so there is no permissive window between create and chmod) and
``chmod`` to be certain. The optional bearer-token gate still composes on top for
callers that want it, but for the local sidecar the file mode is the primary
control — and, unlike a bearer token, it cannot be replayed off-box.

WORKER MODEL / DRAIN
--------------------
The TCP surface uses a bounded worker pool with an explicit graceful-drain state
machine (see ``http.serve``). For the LOCAL sidecar a simpler threaded UDS server
is acceptable and is what we use: a ``ThreadingMixIn`` ``UnixStreamServer`` reusing
the *same* :class:`~llmkit.http._RequestHandler`, so routes/auth/
semaphore behave identically. The application-level completion semaphore in
``http.py`` still bounds concurrent completions here (it is process-wide), so the
sidecar cannot stampede providers even though the connection layer is unbounded.
Drain is best-effort: ``shutdown()`` stops accepting and in-flight daemon handler
threads are not awaited (a local sidecar favors prompt shutdown over waiting on a
possibly-long provider call); ``server_close()`` unlinks the socket file.
"""

from __future__ import annotations

import contextlib
import os
import socket
import socketserver
import stat
import threading
from typing import Any

from llmkit.http import API, _RequestHandler

# Owner-only socket permissions: the OS file mode is the local authz control.
_SOCKET_MODE = 0o600


class _ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Threaded ``AF_UNIX`` HTTP server reusing the shared LLMKit handler.

    The stdlib ``BaseHTTPRequestHandler`` reads/writes over ``rfile``/``wfile``,
    which work identically over an ``AF_UNIX`` stream socket, so the entire TCP
    request path is reused verbatim.
    """

    # Daemonize handler threads so a shutdown is prompt; do not block on possibly
    # long in-flight provider calls (see module docstring — drain is best-effort).
    daemon_threads = True
    # Reuse the connection-oriented stream address (the path). The socket file is
    # unlinked before bind (stale-socket handling) and on close.
    allow_reuse_address = True
    # Give the handler an HTTP-ish server name/port so ``BaseHTTPRequestHandler``
    # helpers that read them do not choke on a Unix path address.
    server_name = "localhost"
    server_port = 0

    def __init__(
        self,
        socket_path: str,
        handler: type[socketserver.BaseRequestHandler],
        *,
        api: API,
    ) -> None:
        self._socket_path = socket_path
        self._api = api
        super().__init__(socket_path, handler)

    def server_bind(self) -> None:
        # Create the socket with owner-only perms with NO permissive window: a
        # restrictive umask governs the mode at bind time, then chmod makes it
        # certain regardless of the inherited umask.
        old_umask = os.umask(0o177)  # 0o666 & ~0o177 == 0o600
        try:
            super().server_bind()
        finally:
            os.umask(old_umask)
        with contextlib.suppress(OSError):
            os.chmod(self._socket_path, _SOCKET_MODE)

    def server_close(self) -> None:
        super().server_close()
        # Clean up the socket file so a later bind on the same path is not
        # blocked by our own stale node.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._socket_path)


def _remove_stale_socket(socket_path: str) -> None:
    """Unlink a pre-existing socket node at ``socket_path`` before binding.

    Only removes it when it is actually a socket, so we never clobber a regular
    file a caller mis-passed as the socket path (that should surface as a bind
    error instead of silent data loss).
    """
    try:
        mode = os.lstat(socket_path).st_mode
    except FileNotFoundError:
        return
    if stat.S_ISSOCK(mode):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(socket_path)


def build_unix_server(api: API, socket_path: str | os.PathLike[str]) -> _ThreadingUnixServer:
    """Construct (but do not run) a UDS server bound at ``socket_path``.

    Removes a stale socket first and binds with ``0o600`` perms. Returned so a
    caller/test can drive ``serve_forever`` / ``shutdown`` / ``server_close``
    explicitly. ``serve_unix`` is the run-forever convenience wrapper.
    """
    path = os.fspath(socket_path)
    _remove_stale_socket(path)

    class _Handler(_RequestHandler):
        pass

    _Handler.api = api
    return _ThreadingUnixServer(path, _Handler, api=api)


def serve_unix(
    api: API,
    socket_path: str | os.PathLike[str],
    *,
    ready_event: threading.Event | None = None,
) -> None:
    """Serve the LLMKit API over an ``AF_UNIX`` socket until shut down.

    Binds a ``0o600`` socket at ``socket_path`` (removing a stale node first),
    then serves the identical HTTP request handling used by the TCP surface.
    Sets ``ready_event`` (if given) once bound and listening — useful to hand off
    to a client thread in tests without a sleep race. Always unlinks the socket
    file on exit.
    """
    server = build_unix_server(api, socket_path)
    if ready_event is not None:
        ready_event.set()
    try:
        server.serve_forever()
    finally:
        # shutdown() is a no-op if serve_forever already returned; server_close
        # closes the listen socket and unlinks the socket file.
        with contextlib.suppress(Exception):  # pragma: no cover - defensive
            server.shutdown()
        server.server_close()


def connect_unix(socket_path: str | os.PathLike[str], *, timeout: float = 10.0) -> socket.socket:
    """Open a client stream socket connected to a UDS llm-kit server (test/CLI helper)."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.connect(os.fspath(socket_path))
    return sock

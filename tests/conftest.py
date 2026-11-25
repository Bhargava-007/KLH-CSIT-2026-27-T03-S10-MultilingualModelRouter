"""Shared pytest fixtures, including a network-blocking socket guard."""

from __future__ import annotations

import socket
import threading
from typing import Any

import pytest

_SOCKETPAIR_STATE = threading.local()


@pytest.fixture(autouse=True)
def block_network_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from opening a real network socket.

    Allows Python's internal socket.socketpair() used by Windows asyncio
    ProactorEventLoop self-pipe initialization, while blocking all other
    socket connect calls.
    """
    real_connect = socket.socket.connect
    real_socketpair = socket.socketpair

    def _guarded_socketpair(*args: Any, **kwargs: Any) -> tuple[socket.socket, socket.socket]:
        _SOCKETPAIR_STATE.active = True
        try:
            return real_socketpair(*args, **kwargs)
        finally:
            _SOCKETPAIR_STATE.active = False

    def _blocked_connect(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
        if getattr(_SOCKETPAIR_STATE, "active", False):
            return real_connect(self, *args, **kwargs)
        raise RuntimeError("Real network connections are disabled during tests")

    def _blocked_connect_ex(self: socket.socket, *args: Any, **kwargs: Any) -> int:
        raise RuntimeError("Real network connections are disabled during tests")

    monkeypatch.setattr(socket, "socketpair", _guarded_socketpair)
    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked_connect_ex)

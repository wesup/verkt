"""Fail-closed platform SandboxBackend selector."""

from __future__ import annotations

import sys

from verkt.domain import SandboxBackend, SandboxUnavailableError
from verkt.sandbox.bwrap import BubblewrapSandbox
from verkt.sandbox.seatbelt import SeatbeltSandbox


def select_sandbox(*, require_verified: bool = True) -> SandboxBackend:
    backend: SandboxBackend
    if sys.platform.startswith("linux"):
        backend = BubblewrapSandbox()
    elif sys.platform == "darwin":
        backend = SeatbeltSandbox()
    else:
        raise SandboxUnavailableError(f"No verified core sandbox backend on platform {sys.platform!r}")

    facts = backend.probe()
    if require_verified and not facts.satisfies_strict(allow_network=False, require_ro=True):
        raise SandboxUnavailableError(f"Sandbox probe failed strict verification: {facts.to_json()}")
    return backend

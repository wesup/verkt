"""Core-only OwnerKeyStore and ApprovalChallenge -> OwnerMandate issuer."""

from __future__ import annotations

import os
import secrets
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path

from verkt.domain import MAX_MANDATE_TTL_MS, OwnerMandate, norm_path


class OwnerKeyStore:
    """Loads or generates core-only 0600 HMAC owner.key strictly outside any workspace."""

    def __init__(self, key_path: str | Path, *, forbidden_workspace: str | Path | None = None) -> None:
        self._path = Path(key_path).expanduser().resolve(strict=False)
        if forbidden_workspace is not None and self._path.is_relative_to(norm_path(str(forbidden_workspace))):
            raise PermissionError("owner.key must NEVER reside inside a project workspace")

    def load_or_create(self) -> bytes:
        if self._path.exists():
            mode = stat.S_IMODE(self._path.stat().st_mode)
            if mode & 0o077:
                raise PermissionError(f"owner.key permissions too broad: {oct(mode)} (expected 0600)")
            data = self._path.read_bytes().strip()
            if len(data) < 32:
                raise ValueError("owner.key must be at least 32 bytes")
            return data
        self._path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self._path.parent, 0o700)
        key = secrets.token_hex(32).encode("ascii")
        fd = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, key)
        finally:
            os.close(fd)
        return key


@dataclass(frozen=True, slots=True)
class ApprovalChallenge:
    challenge_id: str
    run_id: str
    action_hash: str
    expires_at_ms: int


class MandateIssuer:
    """Core-only mandate minting: verifies owner_allowlist in core, never exposes owner.key."""

    MAX_PENDING = 256

    def __init__(self, owner_secret: bytes, owner_allowlist: frozenset[tuple[str, str]]) -> None:
        if len(owner_secret) < 16:
            raise ValueError("owner_secret must be at least 16 bytes")
        self._owner_secret = owner_secret
        self._allowlist = owner_allowlist
        self._pending: dict[str, ApprovalChallenge] = {}

    def _prune_expired(self, now_ms: int) -> None:
        expired = [cid for cid, ch in self._pending.items() if now_ms > ch.expires_at_ms]
        for cid in expired:
            del self._pending[cid]

    def create_challenge(self, *, run_id: str, action_hash: str, ttl_ms: int, now_ms: int) -> ApprovalChallenge:
        if type(ttl_ms) is not int or ttl_ms <= 0 or ttl_ms > MAX_MANDATE_TTL_MS:
            raise ValueError(f"ttl_ms must be int in (0, {MAX_MANDATE_TTL_MS}]")
        if type(now_ms) is not int or now_ms <= 0:
            raise ValueError("now_ms must be a strictly positive int")
        self._prune_expired(now_ms)
        if len(self._pending) >= self.MAX_PENDING:
            oldest = next(iter(self._pending))
            del self._pending[oldest]
        ch = ApprovalChallenge(str(uuid.uuid4()), run_id, action_hash, now_ms + ttl_ms)
        self._pending[ch.challenge_id] = ch
        return ch

    def approve_and_mint(
        self, challenge_id: str, *, channel_id: str, sender_id: str, approved: bool, now_ms: int
    ) -> OwnerMandate | None:
        if type(now_ms) is not int or now_ms <= 0:
            return None
        ch = self._pending.pop(challenge_id, None)
        if ch is None or approved is not True or now_ms > ch.expires_at_ms:
            return None
        if (channel_id, sender_id) not in self._allowlist:
            return None
        return OwnerMandate.sign(
            self._owner_secret,
            run_id=ch.run_id,
            action_hash=ch.action_hash,
            nonce=secrets.token_hex(16),
            issued_by=f"{channel_id}:{sender_id}",
            expires_at_ms=ch.expires_at_ms,
        )

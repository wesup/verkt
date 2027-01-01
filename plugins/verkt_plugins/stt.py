"""Standalone speech-to-text (STT) plugin with honest fail-closed fallbacks."""

from __future__ import annotations

import asyncio
import math
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import httpx

_INT64_MAX = (1 << 63) - 1
_VALID_BACKENDS = frozenset({"auto", "faster_whisper", "openai_api", "none"})
_UNCONFIGURED_ERR = "STT backend not configured or faster-whisper not installed"
_EXT_MIME: dict[str, str] = {
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".mp4": "audio/mp4",
    ".m4a": "audio/x-m4a",
    ".webm": "audio/webm",
}


@dataclass(frozen=True)
class SttConfig:
    """Configuration for audio transcription backends."""

    backend: Literal["auto", "faster_whisper", "openai_api", "none"] = "auto"
    model: str = "base"
    api_base: str = ""
    api_key: str = field(default="", repr=False)
    language: str | None = None
    timeout_sec: float = 60.0
    max_audio_bytes: int = 20 * 1024 * 1024


@dataclass(frozen=True)
class SttResult:
    """Structured result of an STT transcription attempt."""

    ok: bool
    text: str = ""
    backend_used: str = "none"
    error: str | None = None


def _validate_config(cfg: SttConfig) -> str | None:
    if not isinstance(cast(object, cfg), SttConfig):
        return "Invalid SttConfig instance"
    if cfg.backend not in _VALID_BACKENDS:
        return f"Unsupported STT backend: {cfg.backend!r}"
    if not isinstance(cast(object, cfg.model), str) or not cfg.model.strip() or "\x00" in cfg.model:
        return "Invalid STT model name"
    if not isinstance(cast(object, cfg.api_base), str) or "\x00" in cfg.api_base:
        return "Invalid STT api_base"
    if not isinstance(cast(object, cfg.api_key), str) or "\x00" in cfg.api_key:
        return "Invalid STT api_key"
    if cfg.language is not None and (
        not isinstance(cast(object, cfg.language), str) or not cfg.language.strip() or "\x00" in cfg.language
    ):
        return "Invalid STT language"
    if isinstance(cfg.timeout_sec, bool) or not isinstance(cast(object, cfg.timeout_sec), (int, float)):
        return "Invalid STT timeout_sec"
    if not math.isfinite(float(cfg.timeout_sec)) or float(cfg.timeout_sec) <= 0.0:
        return "STT timeout_sec must be finite and > 0"
    if type(cfg.max_audio_bytes) is not int or cfg.max_audio_bytes <= 0 or cfg.max_audio_bytes > _INT64_MAX:
        return "STT max_audio_bytes must be a positive int64"
    return None


def _redact_secret(msg: str, secret: str) -> str:
    return msg.replace(secret, "[REDACTED]") if secret else msg


def _validate_and_read_audio_sync(audio_path: Path, max_audio_bytes: int, *, read_bytes: bool) -> tuple[bytes, str]:
    if not isinstance(cast(object, audio_path), Path):
        raise ValueError("audio_path must be a Path")
    raw_str = str(audio_path)
    if not raw_str or "\x00" in raw_str:
        raise ValueError("Invalid audio_path")
    try:
        lst = os.lstat(audio_path)
    except OSError as exc:
        raise ValueError(f"Audio file not accessible: {exc.strerror or exc}") from exc
    if stat.S_ISLNK(lst.st_mode):
        raise ValueError("Symlink audio_path is not allowed")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError("audio_path must be a regular file")
    if lst.st_size <= 0:
        raise ValueError("Audio file is empty")
    if lst.st_size > max_audio_bytes:
        raise ValueError(f"Audio file exceeds max_audio_bytes ({lst.st_size} > {max_audio_bytes})")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(audio_path, flags)
    except OSError as exc:
        raise ValueError(f"Failed to open audio file: {exc.strerror or exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("audio_path must be a regular file")
        if st.st_size <= 0:
            raise ValueError("Audio file is empty")
        if st.st_size > max_audio_bytes:
            raise ValueError(f"Audio file exceeds max_audio_bytes ({st.st_size} > {max_audio_bytes})")
        data = b""
        if read_bytes:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_audio_bytes:
                    raise ValueError(f"Audio file grew beyond max_audio_bytes ({max_audio_bytes})")
                chunks.append(chunk)
            data = b"".join(chunks)
            if not data:
                raise ValueError("Audio file is empty")
        return data, audio_path.name
    finally:
        os.close(fd)


def _import_faster_whisper() -> Any | None:
    try:
        import faster_whisper  # type: ignore[import-not-found]
    except ImportError:
        return None
    return cast(Any, faster_whisper)


def _transcribe_faster_whisper_sync(fw_mod: Any, audio_path: Path, cfg: SttConfig) -> str:
    whisper_model = fw_mod.WhisperModel(cfg.model, device="cpu", compute_type="int8")
    kwargs: dict[str, Any] = {}
    if cfg.language:
        kwargs["language"] = cfg.language.strip()
    segments, _info = whisper_model.transcribe(str(audio_path), **kwargs)
    parts = [str(getattr(seg, "text", "")).strip() for seg in segments]
    return " ".join(p for p in parts if p).strip()


async def _run_faster_whisper(fw_mod: Any, audio_path: Path, cfg: SttConfig) -> SttResult:
    try:
        text = await asyncio.wait_for(
            asyncio.to_thread(_transcribe_faster_whisper_sync, fw_mod, audio_path, cfg),
            timeout=float(cfg.timeout_sec),
        )
    except TimeoutError:
        return SttResult(ok=False, text="", backend_used="faster_whisper", error="faster-whisper transcription timeout")
    except Exception as exc:
        return SttResult(
            ok=False, text="", backend_used="faster_whisper", error=f"faster-whisper error: {exc}",
        )
    return SttResult(ok=True, text=text, backend_used="faster_whisper")


def _openai_configured(cfg: SttConfig) -> bool:
    base = cfg.api_base.strip()
    return bool(base and cfg.api_key.strip() and (base.startswith("https://") or base.startswith("http://")))


async def _run_openai_api(
    audio_bytes: bytes,
    filename: str,
    cfg: SttConfig,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> SttResult:
    url = f"{cfg.api_base.strip().rstrip('/')}/audio/transcriptions"
    ext = Path(filename).suffix.lower()
    mime = _EXT_MIME.get(ext, "application/octet-stream")
    safe_name = filename if filename and "/" not in filename and "\\" not in filename else "audio.ogg"
    data: dict[str, str] = {"model": cfg.model.strip()}
    if cfg.language:
        data["language"] = cfg.language.strip()
    headers = {"Authorization": f"Bearer {cfg.api_key.strip()}"}
    files = {"file": (safe_name, audio_bytes, mime)}
    timeout = httpx.Timeout(float(cfg.timeout_sec))

    try:
        if http_client is not None:
            resp = await http_client.post(url, headers=headers, data=data, files=files, timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, headers=headers, data=data, files=files, timeout=timeout)
    except httpx.TimeoutException:
        return SttResult(ok=False, text="", backend_used="openai_api", error="STT API request timed out")
    except httpx.HTTPError as exc:
        err = _redact_secret(f"STT API network error: {exc}", cfg.api_key.strip())
        return SttResult(ok=False, text="", backend_used="openai_api", error=err)

    if resp.status_code < 200 or resp.status_code >= 300:
        return SttResult(
            ok=False, text="", backend_used="openai_api", error=f"STT API returned HTTP {resp.status_code}",
        )
    try:
        payload = resp.json()
    except ValueError:
        return SttResult(ok=False, text="", backend_used="openai_api", error="STT API returned invalid JSON")
    if not isinstance(payload, dict):
        return SttResult(ok=False, text="", backend_used="openai_api", error="STT API payload must be a JSON object")
    payload_dict = cast(dict[str, Any], payload)
    raw_text = payload_dict.get("text")
    if not isinstance(raw_text, str):
        return SttResult(ok=False, text="", backend_used="openai_api", error="STT API payload missing string 'text'")
    return SttResult(ok=True, text=raw_text.strip(), backend_used="openai_api")


async def transcribe_audio(
    audio_path: Path,
    cfg: SttConfig,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> SttResult:
    """Transcribe an audio file using faster-whisper or an OpenAI-compatible API, fail-closed."""
    cfg_err = _validate_config(cfg)
    if cfg_err is not None:
        return SttResult(ok=False, text="", backend_used="none", error=cfg_err)

    need_bytes = cfg.backend == "openai_api" or (cfg.backend == "auto" and _openai_configured(cfg))
    try:
        audio_bytes, filename = await asyncio.to_thread(
            _validate_and_read_audio_sync, audio_path, cfg.max_audio_bytes, read_bytes=need_bytes,
        )
    except ValueError as exc:
        return SttResult(ok=False, text="", backend_used="none", error=str(exc))

    if cfg.backend == "none":
        return SttResult(ok=False, text="", backend_used="none", error=_UNCONFIGURED_ERR)

    if cfg.backend == "faster_whisper":
        fw_mod = _import_faster_whisper()
        if fw_mod is None:
            return SttResult(ok=False, text="", backend_used="none", error=_UNCONFIGURED_ERR)
        return await _run_faster_whisper(fw_mod, audio_path, cfg)

    if cfg.backend == "openai_api":
        if not _openai_configured(cfg):
            return SttResult(ok=False, text="", backend_used="none", error=_UNCONFIGURED_ERR)
        return await _run_openai_api(audio_bytes, filename, cfg, http_client=http_client)

    # backend == "auto"
    fw_mod = _import_faster_whisper()
    if fw_mod is not None:
        return await _run_faster_whisper(fw_mod, audio_path, cfg)
    if _openai_configured(cfg):
        return await _run_openai_api(audio_bytes, filename, cfg, http_client=http_client)
    return SttResult(ok=False, text="", backend_used="none", error=_UNCONFIGURED_ERR)

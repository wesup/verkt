"""Telegram media extraction, filename sanitization, and bounded streaming download."""

from __future__ import annotations

import base64
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import httpx

from verkt.storage.stores import SqliteArtifactStore

DEFAULT_MAX_MEDIA_BYTES = 20 * 1024 * 1024  # 20 MB Telegram getFile cap
_CHUNK_SIZE = 65_536
_INT64_MAX = (1 << 63) - 1
_MAX_FILENAME_LEN = 120
_MAX_REPLY_CONTEXT_LEN = 1000

ALLOWED_IMAGE_MIMES = frozenset({"image/jpeg", "image/png", "image/webp"})
ALLOWED_AUDIO_MIMES = frozenset(
    {"audio/ogg", "audio/mpeg", "audio/wav", "audio/mp4", "audio/x-m4a", "audio/webm"}
)
ALLOWED_DOC_MIMES = frozenset(
    {"application/pdf", "text/plain", "text/markdown", "text/csv", "application/json"}
)

_ALLOWED_BY_KIND: dict[str, frozenset[str]] = {
    "image": ALLOWED_IMAGE_MIMES, "audio": ALLOWED_AUDIO_MIMES, "document": ALLOWED_DOC_MIMES,
}
_DEFAULT_FILENAME_BY_KIND: dict[str, str] = {"image": "image.jpg", "audio": "audio.ogg", "document": "document.bin"}
_EXT_TO_MIME: dict[str, str] = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
    ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg", ".mp3": "audio/mpeg",
    ".wav": "audio/wav", ".mp4": "audio/mp4", ".m4a": "audio/x-m4a", ".webm": "audio/webm",
    ".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown",
    ".markdown": "text/markdown", ".csv": "text/csv", ".json": "application/json",
}

_NON_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_DOT_RE = re.compile(r"\.{2,}")
_MULTI_USCORE_RE = re.compile(r"_{2,}")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


@dataclass(frozen=True)
class DownloadedMedia:
    """Validated media payload persisted into SqliteArtifactStore."""

    kind: Literal["image", "audio", "document"]
    mime_type: str
    filename: str
    byte_size: int
    artifact_id: str
    blob_path: Path | None = None
    data_b64: str | None = None


@dataclass(frozen=True)
class ExtractedTgInput:
    """Normalized text, reply context, and media descriptors from a Telegram message."""

    text: str
    media_refs: tuple[dict[str, Any], ...]
    reply_context: str | None = None


def _clean_filename_core(raw: str) -> str:
    # Strip path separators by taking the final non-empty segment after splitting on / and \
    cleaned = _CTRL_RE.sub("", raw)
    parts = [p for p in cleaned.replace("\\", "/").split("/") if p and p not in (".", "..")]
    base = parts[-1] if parts else ""
    base = _NON_SAFE_RE.sub("_", base)
    base = _MULTI_DOT_RE.sub(".", base)
    base = _MULTI_USCORE_RE.sub("_", base)
    base = base.strip("._-")
    if not base:
        return ""
    if len(base) <= _MAX_FILENAME_LEN:
        return base
    # Preserve short extension if present
    dot_idx = base.rfind(".")
    if 0 < dot_idx < len(base) - 1:
        ext = base[dot_idx:]
        if len(ext) <= 16:
            stem_max = _MAX_FILENAME_LEN - len(ext)
            stem = base[:stem_max].rstrip("._-") or "file"
            return f"{stem}{ext}"
    return base[:_MAX_FILENAME_LEN].rstrip("._-")


def sanitize_media_filename(name: str | None, *, fallback: str = "attachment.bin") -> str:
    """Sanitize an untrusted filename: strip traversal, control/unsafe chars, cap length <= 120."""
    safe_fallback = _clean_filename_core(fallback) if isinstance(cast(object, fallback), str) else ""
    if not safe_fallback:
        safe_fallback = "attachment.bin"
    if not isinstance(name, str) or not name.strip():
        return safe_fallback
    # Bound input slice to prevent pathological allocations on giant strings while preserving tail basename
    candidate = name if len(name) <= 4096 else name[-4096:]
    result = _clean_filename_core(candidate)
    return result or safe_fallback


def _clean_text(val: object) -> str:
    if not isinstance(val, str):
        return ""
    return val.replace("\x00", "").strip()


def _clean_reply_snippet(val: object) -> str:
    raw = _clean_text(val)
    if not raw:
        return ""
    collapsed = " ".join(_CTRL_RE.sub(" ", raw).split())
    return collapsed[:_MAX_REPLY_CONTEXT_LEN]


def _parse_reported_size(val: object) -> int | None:
    if type(val) is int and 0 <= val <= _INT64_MAX:
        return val
    return None


def _valid_file_id(val: object) -> str | None:
    if isinstance(val, str) and val.strip() and "\x00" not in val:
        return val.strip()
    return None


def _extract_media_refs(msg: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    refs: list[dict[str, Any]] = []

    photos = msg.get("photo")
    if isinstance(photos, list) and photos:
        valid_photos = [
            cast(dict[str, Any], p)
            for p in cast(list[object], photos)
            if isinstance(p, dict) and _valid_file_id(cast(dict[str, Any], p).get("file_id")) is not None
        ]
        if valid_photos:
            def _photo_key(item: dict[str, Any]) -> tuple[int, int]:
                sz = _parse_reported_size(item.get("file_size")) or 0
                w = item.get("width")
                h = item.get("height")
                area = (w * h) if (type(w) is int and type(h) is int and w > 0 and h > 0) else 0
                return (sz, area)

            best = max(valid_photos, key=_photo_key)
            fid = _valid_file_id(best.get("file_id"))
            if fid is not None:
                refs.append({
                    "file_id": fid,
                    "kind": "image",
                    "mime_type": "image/jpeg",
                    "filename": "photo.jpg",
                    "reported_size": _parse_reported_size(best.get("file_size")),
                })

    voice = msg.get("voice")
    if isinstance(voice, dict):
        v_dict = cast(dict[str, Any], voice)
        if (fid := _valid_file_id(v_dict.get("file_id"))) is not None:
            raw_mime = v_dict.get("mime_type")
            mime = raw_mime.strip().lower() if isinstance(raw_mime, str) and raw_mime.strip() else "audio/ogg"
            refs.append({
                "file_id": fid,
                "kind": "audio",
                "mime_type": mime,
                "filename": "voice.ogg",
                "reported_size": _parse_reported_size(v_dict.get("file_size")),
            })

    audio = msg.get("audio")
    if isinstance(audio, dict):
        a_dict = cast(dict[str, Any], audio)
        if (fid := _valid_file_id(a_dict.get("file_id"))) is not None:
            raw_mime = a_dict.get("mime_type")
            mime = raw_mime.strip().lower() if isinstance(raw_mime, str) and raw_mime.strip() else "audio/mpeg"
            fname = sanitize_media_filename(cast(str | None, a_dict.get("file_name")), fallback="audio.mp3")
            refs.append({
                "file_id": fid,
                "kind": "audio",
                "mime_type": mime,
                "filename": fname,
                "reported_size": _parse_reported_size(a_dict.get("file_size")),
            })

    doc = msg.get("document")
    if isinstance(doc, dict):
        d_dict = cast(dict[str, Any], doc)
        if (fid := _valid_file_id(d_dict.get("file_id"))) is not None:
            raw_mime = d_dict.get("mime_type")
            mime = (
                raw_mime.strip().lower()
                if isinstance(raw_mime, str) and raw_mime.strip()
                else "application/octet-stream"
            )
            fname = sanitize_media_filename(cast(str | None, d_dict.get("file_name")), fallback="document.bin")
            refs.append({
                "file_id": fid,
                "kind": "document",
                "mime_type": mime,
                "filename": fname,
                "reported_size": _parse_reported_size(d_dict.get("file_size")),
            })

    return tuple(refs)


def extract_telegram_message_input(msg: dict[str, Any]) -> ExtractedTgInput:
    """Extract normalized text, caption, reply context, and media descriptors from a Telegram message."""
    if not isinstance(cast(object, msg), dict):
        raise ValueError("Telegram message payload must be a dict")

    msg_text = _clean_text(msg.get("text"))
    caption = _clean_text(msg.get("caption"))
    base_parts = [p for p in (msg_text, caption) if p]
    base_text = "\n".join(base_parts)

    reply_context: str | None = None
    reply = msg.get("reply_to_message")
    if isinstance(reply, dict):
        r_dict = cast(dict[str, Any], reply)
        quoted = _clean_reply_snippet(r_dict.get("text")) or _clean_reply_snippet(r_dict.get("caption"))
        if quoted:
            reply_context = quoted

    if reply_context and base_text:
        combined = f"[Reply to: {reply_context}]\n{base_text}"
    elif reply_context:
        combined = f"[Reply to: {reply_context}]"
    else:
        combined = base_text

    return ExtractedTgInput(text=combined, media_refs=_extract_media_refs(msg), reply_context=reply_context)


def _resolve_allowed_mime(kind: str, mime_type: str, safe_filename: str) -> str:
    if kind not in _ALLOWED_BY_KIND:
        raise ValueError(f"Unsupported media kind: {kind!r}")
    if not isinstance(cast(object, mime_type), str) or "\x00" in mime_type:
        raise ValueError("Invalid mime_type")
    normalized = mime_type.split(";", 1)[0].strip().lower()
    allowed = _ALLOWED_BY_KIND[kind]
    if normalized in allowed:
        return normalized
    if normalized == "application/octet-stream":
        ext = Path(safe_filename).suffix.lower()
        inferred = _EXT_TO_MIME.get(ext)
        if inferred is not None and inferred in allowed:
            return inferred
    raise ValueError(f"Disallowed MIME type {mime_type!r} for kind {kind!r}")


def _validate_tg_file_path(file_path: object) -> str:
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("Telegram getFile returned missing file_path")
    if "\x00" in file_path or "\\" in file_path or file_path.startswith("/") or "://" in file_path:
        raise ValueError(f"Unsafe Telegram file_path: {file_path!r}")
    parts = PurePosixPath(file_path).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Path traversal in Telegram file_path: {file_path!r}")
    return file_path


def _validate_download_args(
    api_base: str,
    file_base: str,
    file_id: str,
    run_id: str | None,
    session_id: str | None,
    max_bytes: int,
    max_inline_image_bytes: int,
) -> None:
    for label, val in (("api_base", api_base), ("file_base", file_base), ("file_id", file_id)):
        if not isinstance(cast(object, val), str) or not val.strip() or "\x00" in val:
            raise ValueError(f"Invalid {label}")
    if run_id is not None and (
        not isinstance(cast(object, run_id), str) or not run_id.strip() or "\x00" in run_id
    ):
        raise ValueError("Invalid run_id")
    if session_id is not None and (
        not isinstance(cast(object, session_id), str) or not session_id.strip() or "\x00" in session_id
    ):
        raise ValueError("Invalid session_id")
    if run_id is None and session_id is None:
        raise ValueError("Either run_id or session_id must be provided")
    if type(max_bytes) is not int or max_bytes <= 0 or max_bytes > _INT64_MAX:
        raise ValueError("max_bytes must be a positive int64")
    if type(max_inline_image_bytes) is not int or max_inline_image_bytes < 0 or max_inline_image_bytes > _INT64_MAX:
        raise ValueError("max_inline_image_bytes must be a non-negative int64")


async def download_telegram_media(
    client: httpx.AsyncClient,
    api_base: str,
    file_base: str,
    file_id: str,
    *,
    kind: Literal["image", "audio", "document"],
    mime_type: str,
    filename: str | None,
    artifact_store: SqliteArtifactStore,
    run_id: str | None = None,
    session_id: str | None = None,
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES,
    max_inline_image_bytes: int = 4 * 1024 * 1024,
    now_ms: int | None = None,
) -> DownloadedMedia:
    """Resolve Telegram file_id via getFile, stream with strict byte cap, and persist to SqliteArtifactStore."""
    _validate_download_args(api_base, file_base, file_id, run_id, session_id, max_bytes, max_inline_image_bytes)
    safe_name = sanitize_media_filename(filename, fallback=_DEFAULT_FILENAME_BY_KIND.get(kind, "attachment.bin"))
    resolved_mime = _resolve_allowed_mime(kind, mime_type, safe_name)

    get_file_url = f"{api_base.strip().rstrip('/')}/getFile"
    resp = await client.post(get_file_url, json={"file_id": file_id.strip()})
    if resp.status_code < 200 or resp.status_code >= 300:
        raise ValueError(f"Telegram getFile failed with HTTP {resp.status_code}")
    body = resp.json()
    if not isinstance(body, dict) or cast(dict[str, Any], body).get("ok") is not True:
        raise ValueError("Telegram getFile returned ok=false")
    result = cast(dict[str, Any], body).get("result")
    if not isinstance(result, dict):
        raise ValueError("Telegram getFile missing result object")
    result_dict = cast(dict[str, Any], result)
    reported = _parse_reported_size(result_dict.get("file_size"))
    if reported is not None and reported > max_bytes:
        raise ValueError(f"Telegram file_size exceeds max_bytes ({reported} > {max_bytes})")
    file_path = _validate_tg_file_path(result_dict.get("file_path"))

    download_url = f"{file_base.strip().rstrip('/')}/{file_path}"
    buf = bytearray()
    total = 0
    async with client.stream("GET", download_url) as stream_resp:
        if stream_resp.status_code < 200 or stream_resp.status_code >= 300:
            raise ValueError(f"Telegram media download failed with HTTP {stream_resp.status_code}")
        cl_hdr = stream_resp.headers.get("content-length")
        if cl_hdr is not None and cl_hdr.strip().isdigit() and int(cl_hdr.strip()) > max_bytes:
            raise ValueError(f"Content-Length exceeds max_bytes ({cl_hdr.strip()} > {max_bytes})")
        async for chunk in stream_resp.aiter_bytes(chunk_size=_CHUNK_SIZE):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Media stream exceeded max_bytes ({max_bytes})")
            buf.extend(chunk)

    if total == 0:
        raise ValueError("Downloaded media is empty")
    raw_bytes = bytes(buf)
    eff_run_id = run_id.strip() if run_id is not None else None
    eff_session_id = session_id.strip() if session_id is not None else (eff_run_id or "")
    ts_ms = now_ms if (type(now_ms) is int and now_ms > 0) else max(1, int(time.time() * 1000))
    token_est = max(0, len(raw_bytes) // 4)
    artifact_id = await artifact_store.store_redacted(
        session_id=eff_session_id, run_id=eff_run_id, kind="evidence_bundle",
        content=raw_bytes, token_estimate=token_est, now_ms=ts_ms,
    )
    digest = hashlib.sha256(raw_bytes).hexdigest()
    blobs_dir = getattr(artifact_store, "_blobs_dir", None)
    blob_path = (Path(blobs_dir) / digest[:2] / digest) if isinstance(blobs_dir, (Path, str)) else None
    data_b64 = (
        base64.b64encode(raw_bytes).decode("ascii")
        if (kind == "image" and len(raw_bytes) <= max_inline_image_bytes)
        else None
    )
    return DownloadedMedia(
        kind=kind, mime_type=resolved_mime, filename=safe_name,
        byte_size=len(raw_bytes), artifact_id=artifact_id, blob_path=blob_path, data_b64=data_b64,
    )

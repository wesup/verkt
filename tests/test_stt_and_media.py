"""Unit and integration tests for plugins/verkt_plugins/stt.py and tg_media.py."""

from __future__ import annotations

import base64
import json
import sqlite3
import sys
import time
import types
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteArtifactStore
from verkt_plugins.stt import SttConfig, SttResult, transcribe_audio
from verkt_plugins.tg_media import (
    DEFAULT_MAX_MEDIA_BYTES,
    DownloadedMedia,
    download_telegram_media,
    extract_telegram_message_input,
    sanitize_media_filename,
)


async def _make_artifact_store(tmp_path: Path, *, session_id: str = "s1", run_id: str = "r1") -> tuple[
    SqliteEngine, SqliteArtifactStore
]:
    engine = SqliteEngine(tmp_path / "verkt.db")
    await engine.migrate()

    def _seed(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO sessions(session_id,lane_key,channel_id,workspace_root,model_profile,status,"
            "created_at_ms,updated_at_ms) VALUES (?,'lane-1','telegram','/w','frontier','ACTIVE',1000,1000)",
            (session_id,),
        )
        conn.execute(
            "INSERT INTO runs(run_id,root_run_id,session_id,role,grant_json,grant_sha256,phase,taint_level,"
            "budget_usd_limit,budget_tokens_limit,max_steps,started_at_ms) "
            "VALUES (?,?,?,'primary','{}','h1','STEP_LOOP','TRUSTED_USER',1.0,10000,10,1000)",
            (run_id, run_id, session_id),
        )

    await engine.run_write(_seed)
    return engine, SqliteArtifactStore(engine, tmp_path / "blobs")


class _ChunkedByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.yielded_chunks = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.yielded_chunks += 1
            yield chunk


# ---------------------------------------------------------------------------
# stt.py tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stt_none_and_unconfigured_auto_return_honest_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "sample.ogg"
    audio.write_bytes(b"OggS-audio-payload")
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    res_none = await transcribe_audio(audio, SttConfig(backend="none"))
    assert res_none == SttResult(
        ok=False,
        text="",
        backend_used="none",
        error="STT backend not configured or faster-whisper not installed",
    )

    res_auto = await transcribe_audio(audio, SttConfig(backend="auto"))
    assert res_auto.ok is False
    assert res_auto.text == ""
    assert res_auto.backend_used == "none"
    assert res_auto.error is not None and "not configured" in res_auto.error


@pytest.mark.asyncio
async def test_stt_openai_api_success_and_error_cases(tmp_path: Path) -> None:
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS-fake-voice-bytes")
    seen: dict[str, Any] = {}

    def _handler_ok(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.read()
        return httpx.Response(200, json={"text": "  hello from speech  "})

    cfg = SttConfig(
        backend="openai_api",
        model="whisper-1",
        api_base="https://api.example.test/v1/",
        api_key="test-token-123",
        language="en",
        timeout_sec=10.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_ok)) as client:
        res = await transcribe_audio(audio, cfg, http_client=client)

    assert res == SttResult(ok=True, text="hello from speech", backend_used="openai_api", error=None)
    assert seen["url"] == "https://api.example.test/v1/audio/transcriptions"
    assert seen["auth"] == "Bearer test-token-123"
    assert b"whisper-1" in seen["body"]
    assert b"OggS-fake-voice-bytes" in seen["body"]

    # 500 error fails closed
    def _handler_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream failure"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_500)) as client:
        res_500 = await transcribe_audio(audio, cfg, http_client=client)
    assert res_500.ok is False
    assert res_500.text == ""
    assert res_500.backend_used == "openai_api"
    assert res_500.error is not None and "500" in res_500.error

    # Timeout fails closed
    def _handler_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_timeout)) as client:
        res_to = await transcribe_audio(audio, cfg, http_client=client)
    assert res_to.ok is False
    assert res_to.text == ""
    assert res_to.backend_used == "openai_api"
    assert res_to.error is not None and "timed out" in res_to.error


@pytest.mark.asyncio
async def test_stt_faster_whisper_lazy_import_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF-fake-wav")

    fake_mod = types.ModuleType("faster_whisper")

    class _Seg:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeWhisperModel:
        def __init__(self, model: str, **_kw: Any) -> None:
            self.model = model

        def transcribe(self, path: str, **_kw: Any) -> tuple[list[_Seg], dict[str, Any]]:
            assert Path(path) == audio
            return ([_Seg("hello"), _Seg("world")], {"language": "en"})

    fake_mod.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)

    res = await transcribe_audio(audio, SttConfig(backend="auto", model="tiny", language="en"))
    assert res == SttResult(ok=True, text="hello world", backend_used="faster_whisper", error=None)


@pytest.mark.asyncio
async def test_stt_rejects_missing_oversized_empty_symlink_and_bad_cfg(tmp_path: Path) -> None:
    cfg = SttConfig(backend="openai_api", api_base="https://api.example.test/v1", api_key="k", max_audio_bytes=32)

    missing = tmp_path / "does_not_exist.ogg"
    res_missing = await transcribe_audio(missing, cfg)
    assert res_missing.ok is False and res_missing.text == ""

    empty = tmp_path / "empty.ogg"
    empty.write_bytes(b"")
    res_empty = await transcribe_audio(empty, cfg)
    assert res_empty.ok is False and res_empty.error is not None and "empty" in res_empty.error.lower()

    big = tmp_path / "big.ogg"
    big.write_bytes(b"x" * 64)
    res_big = await transcribe_audio(big, cfg)
    assert res_big.ok is False and res_big.error is not None and "max_audio_bytes" in res_big.error

    target = tmp_path / "real.ogg"
    target.write_bytes(b"valid-bytes")
    link = tmp_path / "link.ogg"
    link.symlink_to(target)
    res_link = await transcribe_audio(link, cfg)
    assert res_link.ok is False and res_link.error is not None and "symlink" in res_link.error.lower()

    # Fail-closed boundary config values (bool, NaN, Inf, non-positive)
    res_bool = await transcribe_audio(target, SttConfig(timeout_sec=True))  # type: ignore[arg-type]
    assert res_bool.ok is False
    res_nan = await transcribe_audio(target, SttConfig(timeout_sec=float("nan")))
    assert res_nan.ok is False
    res_inf = await transcribe_audio(target, SttConfig(timeout_sec=float("inf")))
    assert res_inf.ok is False


# ---------------------------------------------------------------------------
# tg_media.py tests
# ---------------------------------------------------------------------------


def test_sanitize_media_filename_traversal_controls_length_and_redos() -> None:
    assert sanitize_media_filename("../../etc/passwd") == "passwd"
    assert sanitize_media_filename("..\\..\\Windows\\System32\\cmd.exe") == "cmd.exe"
    assert sanitize_media_filename("bad\x00name\r\n.png") == "badname.png"
    assert sanitize_media_filename(None) == "attachment.bin"
    assert sanitize_media_filename("   /..//..\\   ", fallback="safe.txt") == "safe.txt"

    long_name = "a" * 200 + ".pdf"
    out = sanitize_media_filename(long_name)
    assert len(out) <= 120
    assert out.endswith(".pdf")

    # ReDoS guard: 50 KB adversarial input must complete well under 50 ms
    adversarial = ("../" * 8000) + ("." * 10000) + ("a!" * 8000) + ".txt"
    t0 = time.perf_counter()
    res = sanitize_media_filename(adversarial)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert len(res) <= 120
    assert ".." not in res and "/" not in res and "\\" not in res


def test_extract_telegram_message_input_all_media_and_reply() -> None:
    msg: dict[str, Any] = {
        "caption": "Check these attachments",
        "reply_to_message": {"text": "Earlier quoted context\nwith newline"},
        "photo": [
            {"file_id": "p_small", "width": 90, "height": 90, "file_size": 1200},
            {"file_id": "p_large", "width": 1280, "height": 720, "file_size": 45000},
            {"file_id": "p_med", "width": 320, "height": 180, "file_size": 8000},
        ],
        "voice": {"file_id": "v_1", "file_size": 5000},
        "audio": {"file_id": "a_1", "mime_type": "audio/mpeg", "file_name": "../song.mp3", "file_size": 12000},
        "document": {
            "file_id": "d_1", "mime_type": "application/pdf", "file_name": "../../report.pdf", "file_size": 99,
        },
    }
    extracted = extract_telegram_message_input(msg)
    assert extracted.reply_context == "Earlier quoted context with newline"
    assert "[Reply to: Earlier quoted context with newline]" in extracted.text
    assert "Check these attachments" in extracted.text

    by_id = {m["file_id"]: m for m in extracted.media_refs}
    assert set(by_id) == {"p_large", "v_1", "a_1", "d_1"}
    assert by_id["p_large"]["kind"] == "image"
    assert by_id["v_1"]["kind"] == "audio" and by_id["v_1"]["mime_type"] == "audio/ogg"
    assert by_id["a_1"]["filename"] == "song.mp3"
    assert by_id["d_1"]["filename"] == "report.pdf"


@pytest.mark.asyncio
async def test_download_telegram_media_streaming_abort_when_exceeds_max_bytes(tmp_path: Path) -> None:
    engine, store = await _make_artifact_store(tmp_path)
    try:
        # Lied Content-Length (10 bytes) while actually streaming 3 x 64 KB chunks with max_bytes=100 KB
        stream = _ChunkedByteStream([b"A" * 65536, b"B" * 65536, b"C" * 65536])

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/getFile"):
                return httpx.Response(200, json={"ok": True, "result": {"file_path": "docs/big.txt"}})
            return httpx.Response(200, headers={"Content-Length": "10"}, stream=stream)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            with pytest.raises(ValueError, match="exceeded max_bytes"):
                await download_telegram_media(
                    client,
                    "https://api.telegram.test/botTOKEN",
                    "https://api.telegram.test/file/botTOKEN",
                    "fid-big",
                    kind="document",
                    mime_type="text/plain",
                    filename="big.txt",
                    artifact_store=store,
                    run_id="r1",
                    session_id="s1",
                    max_bytes=100_000,
                )
        # Aborted immediately on chunk 2 without consuming chunk 3
        assert stream.yielded_chunks == 2
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_download_telegram_media_rejects_disallowed_mime_and_traversal(tmp_path: Path) -> None:
    engine, store = await _make_artifact_store(tmp_path)
    try:
        called = {"count": 0}

        def _handler_traversal(request: httpx.Request) -> httpx.Response:
            called["count"] += 1
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "../../etc/passwd"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_traversal)) as client:
            # Disallowed MIME rejected BEFORE any HTTP call
            with pytest.raises(ValueError, match="Disallowed MIME"):
                await download_telegram_media(
                    client,
                    "https://api.telegram.test/botTOKEN",
                    "https://api.telegram.test/file/botTOKEN",
                    "fid-exe",
                    kind="document",
                    mime_type="application/x-executable",
                    filename="payload.bin",
                    artifact_store=store,
                    run_id="r1",
                    session_id="s1",
                )
            assert called["count"] == 0

            # octet-stream with disallowed extension rejected
            with pytest.raises(ValueError, match="Disallowed MIME"):
                await download_telegram_media(
                    client,
                    "https://api.telegram.test/botTOKEN",
                    "https://api.telegram.test/file/botTOKEN",
                    "fid-sh",
                    kind="document",
                    mime_type="application/octet-stream",
                    filename="evil.sh",
                    artifact_store=store,
                    run_id="r1",
                    session_id="s1",
                )
            assert called["count"] == 0

            # Path traversal in Telegram getFile response rejected
            with pytest.raises(ValueError, match="traversal"):
                await download_telegram_media(
                    client,
                    "https://api.telegram.test/botTOKEN",
                    "https://api.telegram.test/file/botTOKEN",
                    "fid-trav",
                    kind="document",
                    mime_type="text/plain",
                    filename="ok.txt",
                    artifact_store=store,
                    run_id="r1",
                    session_id="s1",
                )
            assert called["count"] == 1
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_download_telegram_media_persists_image_voice_doc_in_real_store(tmp_path: Path) -> None:
    engine, store = await _make_artifact_store(tmp_path)
    try:
        payloads = {
            "photos/img.png": b"\x89PNG\r\n\x1a\nfake-png-bytes",
            "voice/v1.ogg": b"OggS-voice-content",
            "docs/notes.md": b"# Hello\nMarkdown document\n",
        }

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/getFile"):
                req_json = json.loads(request.read().decode("utf-8"))
                mapping = {"f-img": "photos/img.png", "f-voice": "voice/v1.ogg", "f-doc": "docs/notes.md"}
                return httpx.Response(200, json={"ok": True, "result": {"file_path": mapping[req_json["file_id"]]}})
            for rel, content in payloads.items():
                if request.url.path.endswith(rel):
                    return httpx.Response(200, content=content)
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            img = await download_telegram_media(
                client,
                "https://api.telegram.test/botT",
                "https://api.telegram.test/file/botT",
                "f-img",
                kind="image",
                mime_type="image/png",
                filename="../dir/img.png",
                artifact_store=store,
                run_id="r1",
                session_id="s1",
            )
            assert isinstance(img, DownloadedMedia)
            assert img.filename == "img.png"
            assert img.mime_type == "image/png"
            assert img.byte_size == len(payloads["photos/img.png"])
            assert img.data_b64 == base64.b64encode(payloads["photos/img.png"]).decode("ascii")

            # Image larger than max_inline_image_bytes omits data_b64
            img_no_inline = await download_telegram_media(
                client,
                "https://api.telegram.test/botT",
                "https://api.telegram.test/file/botT",
                "f-img",
                kind="image",
                mime_type="image/png",
                filename="img.png",
                artifact_store=store,
                run_id="r1",
                session_id="s1",
                max_inline_image_bytes=4,
            )
            assert img_no_inline.data_b64 is None

            voice = await download_telegram_media(
                client,
                "https://api.telegram.test/botT",
                "https://api.telegram.test/file/botT",
                "f-voice",
                kind="audio",
                mime_type="audio/ogg",
                filename="voice.ogg",
                artifact_store=store,
                run_id="r1",
                session_id="s1",
            )
            assert voice.data_b64 is None
            assert voice.mime_type == "audio/ogg"

            # octet-stream fallback to text/markdown via .md extension
            doc = await download_telegram_media(
                client,
                "https://api.telegram.test/botT",
                "https://api.telegram.test/file/botT",
                "f-doc",
                kind="document",
                mime_type="application/octet-stream",
                filename="notes.md",
                artifact_store=store,
                run_id="r1",
                session_id="s1",
            )
            assert doc.mime_type == "text/markdown"
            assert doc.data_b64 is None

        # Verify real persistence in SqliteArtifactStore
        for media, expected in (
            (img, payloads["photos/img.png"]),
            (voice, payloads["voice/v1.ogg"]),
            (doc, payloads["docs/notes.md"]),
        ):
            stored = await store.read_redacted(media.artifact_id, session_id="s1")
            assert stored is not None
            raw_data, size = stored
            assert raw_data == expected
            assert size == len(expected)

        assert DEFAULT_MAX_MEDIA_BYTES == 20 * 1024 * 1024
    finally:
        await engine.close()

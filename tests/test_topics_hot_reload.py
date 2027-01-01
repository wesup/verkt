"""Red-proof tests for Wave E2: TopicsHotReloader and TelegramChannelBot hot-reload."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from test_channel_telegram import _LocalTelegramServer, _mk_update

from verkt_plugins import profile_topics as pt
from verkt_plugins.channel_telegram import TelegramChannelBot, TelegramConfig
from verkt_plugins.profile_topics import TopicsHotReloader, TopicsRegistry, load_topics_config


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _bump_mtime(path: Path, delta_ns: int = 5_000_000_000) -> None:
    st = os.lstat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + delta_ns))


def test_corrupt_json_keeps_previous_config(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    cfg_path = _write_json(
        tmp_path / "topics.json",
        {"topics": [{"topic_id": "alpha", "chat_id": -1001, "thread_id": 10, "workspace": str(ws)}]},
    )

    reloader = TopicsHotReloader(cfg_path, state_dir=state_dir)
    prev_cfg = reloader.current
    assert isinstance(prev_cfg, TopicsRegistry)
    assert prev_cfg.get("alpha") is not None
    assert reloader.reload_count == 0
    assert reloader.last_error is None
    assert reloader.last_sha256 is not None

    # Overwrite with corrupt JSON -> fail-closed, keep previous config, zero exception
    cfg_path.write_text("{broken", encoding="utf-8")
    _bump_mtime(cfg_path)
    reg, reloaded = reloader.maybe_reload()
    assert reloaded is False
    assert reg is prev_cfg
    assert reloader.current is prev_cfg
    assert reloader.reload_count == 0
    assert reloader.last_error is not None and len(reloader.last_error) > 0

    # Recovery after fixing file clears last_error and activates new config
    _write_json(
        cfg_path,
        {"topics": [{"topic_id": "beta", "chat_id": -1001, "thread_id": 20, "workspace": str(ws)}]},
    )
    _bump_mtime(cfg_path, delta_ns=10_000_000_000)
    reg2, reloaded2 = reloader.maybe_reload()
    assert reloaded2 is True
    assert reg2 is not prev_cfg
    assert reg2.get("beta") is not None
    assert reg2.get("alpha") is None
    assert reloader.reload_count == 1
    assert reloader.last_error is None


def test_valid_update_reloads_cleanly(tmp_path: Path) -> None:
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    cfg_path = _write_json(
        tmp_path / "topics.json",
        {
            "topics": [
                {"topic_id": "t1", "chat_id": -1002, "thread_id": 11, "workspace": str(ws1), "effort": "low"},
            ],
        },
    )

    initial = load_topics_config(cfg_path, state_dir=state_dir)
    reloader = TopicsHotReloader(cfg_path, initial, state_dir=state_dir)
    first_sha = reloader.last_sha256
    assert first_sha is not None

    _write_json(
        cfg_path,
        {
            "topics": [
                {"topic_id": "t1", "chat_id": -1002, "thread_id": 11, "workspace": str(ws2), "effort": "high"},
                {"topic_id": "t2", "chat_id": -1002, "thread_id": 22, "workspace": str(ws1)},
            ],
        },
    )
    _bump_mtime(cfg_path)

    new_cfg, reloaded = reloader.maybe_reload()
    assert reloaded is True
    assert reloader.reload_count == 1
    assert reloader.last_error is None
    assert reloader.last_sha256 != first_sha
    t1 = new_cfg.resolve((-1002, 11))
    t2 = new_cfg.resolve((-1002, 22))
    assert t1 is not None and t1.workspace == ws2.resolve() and t1.effort == "high"
    assert t2 is not None and t2.topic_id == "t2" and t2.workspace == ws1.resolve()


def test_unchanged_mtime_fast_path_and_sha256_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    cfg_path = _write_json(
        tmp_path / "topics.json",
        {"topics": [{"topic_id": "fast", "chat_id": -1003, "thread_id": 33, "workspace": str(ws)}]},
    )

    reloader = TopicsHotReloader(cfg_path, state_dir=state_dir)
    prev_cfg = reloader.current

    open_calls = 0
    orig_open = pt._open_regular_nofollow

    def _counting_open(p: Path) -> int:
        nonlocal open_calls
        open_calls += 1
        return orig_open(p)

    parse_calls = 0
    orig_parse = pt._parse_topics_bytes

    def _counting_parse(raw: bytes, *, state_dir: Path, deny_paths: Any = ()) -> TopicsRegistry:
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(raw, state_dir=state_dir, deny_paths=deny_paths)

    monkeypatch.setattr(pt, "_open_regular_nofollow", _counting_open)
    monkeypatch.setattr(pt, "_parse_topics_bytes", _counting_parse)

    # 1. Unchanged (mtime_ns, size) -> fast path with ZERO file open / JSON parse
    reg, reloaded = reloader.maybe_reload()
    assert reloaded is False
    assert reg is prev_cfg
    assert open_calls == 0
    assert parse_calls == 0

    # 2. Rewritten identical bytes with new mtime -> reads for sha256, dedups without JSON parse
    raw = cfg_path.read_bytes()
    cfg_path.write_bytes(raw)
    _bump_mtime(cfg_path)
    reg2, reloaded2 = reloader.maybe_reload()
    assert reloaded2 is False
    assert reg2 is prev_cfg
    assert reloader.reload_count == 0
    assert open_calls == 1
    assert parse_calls == 0

    # 3. Subsequent call after sha256 dedup hits fast path again
    reg3, reloaded3 = reloader.maybe_reload()
    assert reloaded3 is False
    assert reg3 is prev_cfg
    assert open_calls == 1
    assert parse_calls == 0


def test_adversarial_schema_symlink_missing_dir_fail_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    cfg_path = _write_json(
        tmp_path / "topics.json",
        {"topics": [{"topic_id": "safe", "chat_id": -1004, "thread_id": 44, "workspace": str(ws)}]},
    )

    reloader = TopicsHotReloader(cfg_path, state_dir=state_dir)
    prev_cfg = reloader.current

    # 1. Unknown schema key
    _write_json(
        cfg_path,
        {"topics": [{"topic_id": "safe", "workspace": str(ws), "evil_extra": True}]},
    )
    _bump_mtime(cfg_path, 1_000_000_000)
    reg, reloaded = reloader.maybe_reload()
    assert reloaded is False and reg is prev_cfg
    assert reloader.last_error is not None and "Unknown keys" in reloader.last_error

    # 2. Symlink replacement
    other_valid = _write_json(
        tmp_path / "other.json",
        {"topics": [{"topic_id": "hijack", "workspace": str(ws)}]},
    )
    cfg_path.unlink()
    cfg_path.symlink_to(other_valid)
    reg, reloaded = reloader.maybe_reload()
    assert reloaded is False and reg is prev_cfg
    assert reloader.last_error is not None and "symlink" in reloader.last_error.lower()

    # 3. Missing file
    cfg_path.unlink()
    reg, reloaded = reloader.maybe_reload()
    assert reloaded is False and reg is prev_cfg
    assert reloader.last_error is not None

    # 4. Directory in place of file
    cfg_path.mkdir()
    reg, reloaded = reloader.maybe_reload()
    assert reloaded is False and reg is prev_cfg
    assert reloader.last_error is not None
    cfg_path.rmdir()

    # 5. Constructor fail-closed checks
    with pytest.raises(ValueError):
        TopicsHotReloader(Path("   "), state_dir=state_dir)
    with pytest.raises(TypeError):
        TopicsHotReloader(
            other_valid,
            "not-a-registry",  # type: ignore[arg-type]
            state_dir=state_dir,
        )


async def test_telegram_bot_hot_reload_and_corrupt_config_resilience(tmp_path: Path) -> None:
    ws_a1 = tmp_path / "ws_a1"
    ws_a2 = tmp_path / "ws_a2"
    ws_b = tmp_path / "ws_b"
    ws_default = tmp_path / "ws_default"
    for d in (ws_a1, ws_a2, ws_b, ws_default):
        d.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    topics_cfg = _write_json(
        tmp_path / "topics.json",
        {
            "topics": [
                {"topic_id": "topic_a", "chat_id": -100900, "thread_id": 101, "workspace": str(ws_a1)},
            ],
        },
    )

    token = "666777:HOT_RELOAD_TG_TOKEN"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws_default,
            state_dir=state_dir,
            api_base=srv.base_url,
            poll_timeout_sec=1,
            topics_config=topics_cfg,
        )
        async with TelegramChannelBot(cfg) as bot:
            assert bot._topics_reloader is not None

            # Initial topic works
            await bot.handle_update(_mk_update(1, user_id=1001, chat_id=-100900, text="/topic", thread_id=101))
            assert "topic: topic_a" in srv.sent_messages()[-1]["text"]
            assert bot._active_ws((-100900, 101)) == ws_a1.resolve()

            # Corrupt topics.json -> bot does NOT crash and preserves topic_a
            topics_cfg.write_text("{corrupt json", encoding="utf-8")
            _bump_mtime(topics_cfg)
            await bot.handle_update(_mk_update(2, user_id=1001, chat_id=-100900, text="/topic", thread_id=101))
            assert "topic: topic_a" in srv.sent_messages()[-1]["text"]
            assert bot._active_ws((-100900, 101)) == ws_a1.resolve()
            assert bot._topics_reloader.last_error is not None
            assert bot._topics_reloader.reload_count == 0

            # Valid update -> reloads cleanly and activates topic_b + updated ws_a2
            _write_json(
                topics_cfg,
                {
                    "topics": [
                        {"topic_id": "topic_a", "chat_id": -100900, "thread_id": 101, "workspace": str(ws_a2)},
                        {"topic_id": "topic_b", "chat_id": -100900, "thread_id": 202, "workspace": str(ws_b)},
                    ],
                },
            )
            _bump_mtime(topics_cfg, 10_000_000_000)
            await bot.handle_update(_mk_update(3, user_id=1001, chat_id=-100900, text="/topic", thread_id=202))
            assert "topic: topic_b" in srv.sent_messages()[-1]["text"]
            assert bot._active_ws((-100900, 101)) == ws_a2.resolve()
            assert bot._active_ws((-100900, 202)) == ws_b.resolve()
            assert bot._topics_reloader.reload_count == 1
            assert bot._topics_reloader.last_error is None
    finally:
        srv.close()

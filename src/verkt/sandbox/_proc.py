"""Shared fail-closed rlimits and deadlock-free non-blocking stdio capture for sandboxes."""

from __future__ import annotations

import contextlib
import errno
import os
import resource
import selectors
import signal
import subprocess
import threading
import time

from verkt.domain import ResourceLimits


def apply_rlimits_strict(limits: ResourceLimits) -> None:
    """Apply resource limits in child before exec; never silently swallow failures."""
    pairs = (
        (resource.RLIMIT_AS, limits.rlimit_as_mb * 1024 * 1024),
        (resource.RLIMIT_CPU, limits.rlimit_cpu_sec),
        (resource.RLIMIT_FSIZE, limits.rlimit_fsize_mb * 1024 * 1024),
        (resource.RLIMIT_NOFILE, limits.rlimit_nofile),
    )
    for res_id, soft_target in pairs:
        _, hard = resource.getrlimit(res_id)
        val = soft_target if hard == resource.RLIM_INFINITY else min(soft_target, hard)
        resource.setrlimit(res_id, (val, hard))


def run_bounded_process(
    argv: list[str],
    *,
    env: dict[str, str],
    limits: ResourceLimits,
    stdin_bytes: bytes = b"",
    cwd: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, bytes, bytes]:
    """Run process in isolated process group with deadlock-free non-blocking stdin/stdout/stderr."""
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if stdin_bytes else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=cwd,
        start_new_session=True,
        preexec_fn=lambda: apply_rlimits_strict(limits),
    )
    assert proc.stdout is not None and proc.stderr is not None
    sel = selectors.DefaultSelector()
    os.set_blocking(proc.stdout.fileno(), False)
    os.set_blocking(proc.stderr.fileno(), False)
    sel.register(proc.stdout, selectors.EVENT_READ, "out")
    sel.register(proc.stderr, selectors.EVENT_READ, "err")

    in_view = memoryview(stdin_bytes)
    in_pos = 0
    if stdin_bytes and proc.stdin is not None:
        os.set_blocking(proc.stdin.fileno(), False)
        sel.register(proc.stdin, selectors.EVENT_WRITE, "in")

    out_buf, err_buf = bytearray(), bytearray()
    deadline = time.monotonic() + limits.wall_timeout_sec
    timed_out, cancelled = False, False

    try:
        while sel.get_map():
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                break
            poll_t = min(rem, 0.05 if cancel_event is not None else 0.25)
            for key, _ in sel.select(timeout=poll_t):
                if key.data == "in":
                    try:
                        written = os.write(key.fd, in_view[in_pos : in_pos + 16384])
                        in_pos += written
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                            continue
                        in_pos = len(in_view)
                    if in_pos >= len(in_view):
                        sel.unregister(key.fileobj)
                        if proc.stdin is not None:
                            with contextlib.suppress(OSError):
                                proc.stdin.close()
                    continue
                try:
                    chunk = os.read(key.fd, 8192)
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    chunk = b""
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                buf = out_buf if key.data == "out" else err_buf
                if len(buf) < limits.max_output_bytes:
                    buf.extend(chunk[: limits.max_output_bytes - len(buf)])
    finally:
        sel.close()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()

    if not timed_out and not cancelled:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                break
            try:
                code = proc.wait(timeout=min(max(0.05, rem), 0.1 if cancel_event is not None else max(0.05, rem)))
                return code, bytes(out_buf), bytes(err_buf)
            except subprocess.TimeoutExpired:
                if cancel_event is None:
                    timed_out = True
                    break

    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    if cancelled:
        return 137, bytes(out_buf), bytes(err_buf) + b"\n[VERKT_SANDBOX_KILLED]"
    return 124, bytes(out_buf), bytes(err_buf) + b"\n[VERKT_SANDBOX_TIMEOUT]"

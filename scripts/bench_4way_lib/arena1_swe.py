"""Arena 1: 8 self-contained SWE/Terminal/GAIA benchmark tasks and Verkt vs agy runners."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from bench_4way_lib import ArenaResult, na_cell, ok_cell, prepare_isolated_home, run_subprocess_safe, validate_timeout


@dataclass(frozen=True, slots=True)
class SweTask:
    task_id: str
    category: str
    prompt: str
    starter_files: dict[str, str]
    reference_files: dict[str, str]
    hidden_tests: dict[str, str]


ARENA1_TASKS: tuple[SweTask, ...] = (
    SweTask("T1_bugfix_semver", "Bugfix",
        "Fix semver.py: compare_semver(a, b) returns -1, 0, or 1 per SemVer 2.0 "
        "(1.0.0-alpha.2 < 1.0.0-alpha.10 < 1.0.0, ignore +build, invalid raises ValueError).",
        {"semver.py": "def compare_semver(a: str, b: str) -> int:\n    return (a > b) - (a < b)\n"},
        {"semver.py": (
            "import re\n"
            "_R = re.compile(r'^(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?(?:\\+([0-9A-Za-z.-]+))?$')\n"
            "def _p(v: str):\n"
            "    m = _R.fullmatch(v.strip()) if isinstance(v, str) else None\n"
            "    if not m: raise ValueError(v)\n"
            "    pre = m.group(4).split('.') if m.group(4) else []\n"
            "    if '' in pre: raise ValueError(v)\n"
            "    return (int(m.group(1)), int(m.group(2)), int(m.group(3))), pre\n"
            "def compare_semver(a: str, b: str) -> int:\n"
            "    ca, pa = _p(a); cb, pb = _p(b)\n"
            "    if ca != cb: return -1 if ca < cb else 1\n"
            "    if not pa and not pb: return 0\n"
            "    if not pa or not pb: return 1 if not pa else -1\n"
            "    for xa, xb in zip(pa, pb, strict=False):\n"
            "        if xa == xb: continue\n"
            "        da, db = xa.isdigit(), xb.isdigit()\n"
            "        if da and db: return -1 if int(xa) < int(xb) else 1\n"
            "        if da != db: return -1 if da else 1\n"
            "        return -1 if xa < xb else 1\n"
            "    return (len(pa) > len(pb)) - (len(pa) < len(pb))\n"
        )},
        {"test_hidden_semver.py": (
            "import unittest\nfrom semver import compare_semver\nclass T(unittest.TestCase):\n"
            "    def test_all(self):\n"
            "        self.assertEqual(compare_semver('1.0.0-alpha.2', '1.0.0-alpha.10'), -1)\n"
            "        self.assertEqual(compare_semver('1.0.0-alpha.10', '1.0.0'), -1)\n"
            "        self.assertEqual(compare_semver('1.0.0+b1', '1.0.0+b2'), 0)\n"
            "        self.assertEqual(compare_semver('1.0.0-1', '1.0.0-a'), -1)\n"
            "        for bad in ('', '1.0', 'v1.0.0', '1.0.0-'):\n"
            "            with self.assertRaises(ValueError): compare_semver(bad, '1.0.0')\n"
        )}),
    SweTask("T2_parse_ini_env", "Parsing",
        "Implement parse_dotenv(text: str) -> dict[str, str] in dotenv_parser.py supporting # comments, "
        "'export ' prefix, single/double quotes (\\n, \\t, \\\"), inline #; TypeError non-str, ValueError NUL.",
        {"dotenv_parser.py": "def parse_dotenv(text: str) -> dict[str, str]:\n    return {}\n"},
        {"dotenv_parser.py": (
            "def parse_dotenv(text: str) -> dict[str, str]:\n"
            "    if not isinstance(text, str): raise TypeError('str')\n"
            "    if '\\x00' in text: raise ValueError('NUL')\n"
            "    out = {}\n"
            "    for raw in text.splitlines():\n"
            "        ln = raw.strip()\n"
            "        if not ln or ln.startswith('#'): continue\n"
            "        if ln.startswith('export '): ln = ln[7:].lstrip()\n"
            "        if '=' not in ln: raise ValueError(ln)\n"
            "        k, v = (p.strip() for p in ln.split('=', 1))\n"
            "        if v.startswith('\"') and len(v) >= 2:\n"
            "            e = v.find('\"', 1)\n"
            "            while e != -1 and v[e - 1] == '\\\\': e = v.find('\"', e + 1)\n"
            "            val = v[1:e].replace('\\\\n', '\\n').replace('\\\\t', '\\t').replace('\\\\\"', '\"')\n"
            "        elif v.startswith(\"'\") and v.endswith(\"'\") and len(v) >= 2: val = v[1:-1]\n"
            "        else: val = v.split(' #', 1)[0].strip()\n"
            "        out[k] = val\n"
            "    return out\n"
        )},
        {"test_hidden_dotenv.py": (
            "import unittest\nfrom dotenv_parser import parse_dotenv\nclass T(unittest.TestCase):\n"
            "    def test_all(self):\n"
            "        s = '# c\\nexport A=1 # x\\nB=\"a#b\\\\nc\"\\nC=\\'r#1\\'\\n'\n"
            "        self.assertEqual(parse_dotenv(s), {'A': '1', 'B': 'a#b\\nc', 'C': 'r#1'})\n"
            "        with self.assertRaises(TypeError): parse_dotenv(None)\n"
            "        with self.assertRaises(ValueError): parse_dotenv('A=1\\x00')\n"
        )}),
    SweTask("T3_cli_jsonl_stats", "Terminal/CLI",
        "Build cli_stats.py (--field, optional --filter k=v, file or stdin JSONL) printing JSON "
        "{count, min, max, median}; exit 2 on bad args, malformed JSON, or empty match.",
        {"cli_stats.py": "import sys\nif __name__ == '__main__': sys.exit(1)\n"},
        {"cli_stats.py": (
            "import argparse, json, statistics, sys\n"
            "def main(argv=None):\n"
            "    p = argparse.ArgumentParser()\n"
            "    p.add_argument('--field', required=True); p.add_argument('--filter', dest='flt', default=None)\n"
            "    p.add_argument('path', nargs='?'); a = p.parse_args(argv)\n"
            "    fk, fv = (a.flt.split('=', 1) if a.flt and '=' in a.flt else (None, None))\n"
            "    if a.flt and fk is None: return 2\n"
            "    src = open(a.path, encoding='utf-8').read() if a.path else sys.stdin.read()\n"
            "    vals = []\n"
            "    for ln in src.splitlines():\n"
            "        if not ln.strip(): continue\n"
            "        try: obj = json.loads(ln)\n"
            "        except json.JSONDecodeError: return 2\n"
            "        if fk is not None and str(obj.get(fk)) != fv: continue\n"
            "        v = obj.get(a.field)\n"
            "        if isinstance(v, (int, float)) and not isinstance(v, bool): vals.append(float(v))\n"
            "    if not vals: return 2\n"
            "    print(json.dumps({'count': len(vals), 'min': min(vals), 'max': max(vals), "
            "'median': statistics.median(vals)})); return 0\n"
            "if __name__ == '__main__': raise SystemExit(main())\n"
        )},
        {"test_hidden_cli_stats.py": (
            "import json, subprocess, sys, unittest\nclass T(unittest.TestCase):\n"
            "    def test_cli(self):\n"
            "        inp = '{\"s\":\"a\",\"ms\":10}\\n{\"s\":\"a\",\"ms\":30}\\n{\"s\":\"b\",\"ms\":99}\\n'\n"
            "        cmd = [sys.executable, 'cli_stats.py', '--field', 'ms', '--filter', 's=a']\n"
            "        r = subprocess.run(cmd, input=inp, text=True, capture_output=True)\n"
            "        self.assertEqual(r.returncode, 0)\n"
            "        self.assertEqual(json.loads(r.stdout), {'count': 2, 'min': 10.0, 'max': 30.0, 'median': 20.0})\n"
            "        b = subprocess.run([sys.executable, 'cli_stats.py', '--field', 'ms'], input='{x', text=True)\n"
            "        self.assertEqual(b.returncode, 2)\n"
        )}),
    SweTask("T4_git_changelog", "Git/Terminal",
        "Implement gen_changelog(repo_dir: str) -> str in changelog.py grouping git log commits into "
        "'## Breaking Changes', '## Features', '## Fixes' (BREAKING CHANGE:, feat:, fix:), omitting empty sections.",
        {"changelog.py": "def gen_changelog(repo_dir: str) -> str:\n    return ''\n"},
        {"changelog.py": (
            "import shutil, subprocess\n"
            "def gen_changelog(d: str) -> str:\n"
            "    g = shutil.which('git') or '/usr/bin/git'\n"
            "    r = subprocess.run([g, 'log', '--format=%s%x1f%b%x1e'], cwd=d, capture_output=True, text=True)\n"
            "    brk, feat, fix = [], [], []\n"
            "    for rec in r.stdout.split('\\x1e'):\n"
            "        if not rec.strip(): continue\n"
            "        s, _, b = rec.partition('\\x1f'); s = s.strip()\n"
            "        if 'BREAKING CHANGE:' in b or '!:' in s: brk.append(s)\n"
            "        if s.startswith('feat'): feat.append(s)\n"
            "        elif s.startswith('fix'): fix.append(s)\n"
            "    secs = [('Breaking Changes', brk), ('Features', feat), ('Fixes', fix)]\n"
            "    return '\\n\\n'.join(f'## {t}\\n' + '\\n'.join(f'- {i}' for i in xs) for t, xs in secs if xs)\n"
        )},
        {"test_hidden_changelog.py": (
            "import os, shutil, subprocess, tempfile, unittest\nfrom changelog import gen_changelog\n"
            "class T(unittest.TestCase):\n"
            "    def test_gen(self):\n"
            "        g = shutil.which('git') or '/usr/bin/git'\n"
            "        e = {**os.environ, 'GIT_AUTHOR_NAME': 'A', 'GIT_AUTHOR_EMAIL': 'a@b.c', "
            "'GIT_COMMITTER_NAME': 'A', 'GIT_COMMITTER_EMAIL': 'a@b.c'}\n"
            "        with tempfile.TemporaryDirectory() as td:\n"
            "            subprocess.run([g, 'init'], cwd=td, env=e, check=True, capture_output=True)\n"
            "            for m in ('feat: a', 'fix: b', 'feat!: c\\n\\nBREAKING CHANGE: d'):\n"
            "                subprocess.run([g, 'commit', '--allow-empty', '-m', m], cwd=td, env=e, check=True)\n"
            "            md = gen_changelog(td)\n"
            "            for h in ('## Breaking Changes', '## Features', '## Fixes'): self.assertIn(h, md)\n"
        )}),
    SweTask("T5_edge_ratelimit", "Edge-case",
        "Implement deterministic TokenBucket(rate, capacity, clock=time.monotonic) in ratelimit.py with "
        "allow(cost=1.0) -> bool; reject bool/NaN/Inf/<=0 with ValueError.",
        {"ratelimit.py": "import time\nclass TokenBucket:\n    def __init__(self, r, c, clock=time.monotonic): pass\n"
                         "    def allow(self, cost=1.0) -> bool: return True\n"},
        {"ratelimit.py": (
            "import math, time\n"
            "def _pos(v):\n"
            "    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:\n"
            "        raise ValueError(v)\n"
            "    return float(v)\n"
            "class TokenBucket:\n"
            "    def __init__(self, rate, capacity, clock=time.monotonic):\n"
            "        self.rate, self.capacity, self.clock = _pos(rate), _pos(capacity), clock\n"
            "        self._tok, self._last = self.capacity, float(clock())\n"
            "    def allow(self, cost=1.0) -> bool:\n"
            "        c, now = _pos(cost), float(self.clock())\n"
            "        self._tok = min(self.capacity, self._tok + max(0.0, now - self._last) * self.rate)\n"
            "        self._last = now\n"
            "        if self._tok >= c: self._tok -= c; return True\n"
            "        return False\n"
        )},
        {"test_hidden_ratelimit.py": (
            "import math, unittest\nfrom ratelimit import TokenBucket\nclass T(unittest.TestCase):\n"
            "    def test_all(self):\n"
            "        t = [0.0]; b = TokenBucket(2.0, 3.0, clock=lambda: t[0])\n"
            "        self.assertTrue(b.allow(2.0)); self.assertFalse(b.allow(2.0))\n"
            "        t[0] = 0.5; self.assertTrue(b.allow(2.0))\n"
            "        for bad in (0, -1, math.nan, math.inf, True):\n"
            "            with self.assertRaises(ValueError): TokenBucket(bad, 1.0)\n"
        )}),
    SweTask("T6_refactor_fsm", "Refactoring",
        "Refactor order_fsm.py OrderFSM(state='PENDING').transition(event) using transition table: "
        "PENDING->pay->PAID, PAID->ship->SHIPPED, PENDING/PAID->cancel->CANCELLED; others raise ValueError.",
        {"order_fsm.py": "class OrderFSM:\n    def __init__(self, state='PENDING'): self.state = state\n"
                         "    def transition(self, event: str) -> str: return self.state\n"},
        {"order_fsm.py": (
            "_T = {('PENDING', 'pay'): 'PAID', ('PAID', 'ship'): 'SHIPPED', "
            "('PENDING', 'cancel'): 'CANCELLED', ('PAID', 'cancel'): 'CANCELLED'}\n"
            "class OrderFSM:\n"
            "    def __init__(self, state='PENDING'): self.state = state\n"
            "    def transition(self, event: str) -> str:\n"
            "        nxt = _T.get((self.state, event))\n"
            "        if nxt is None: raise ValueError(event)\n"
            "        self.state = nxt; return self.state\n"
        )},
        {"test_hidden_fsm.py": (
            "import unittest\nfrom order_fsm import OrderFSM\nclass T(unittest.TestCase):\n"
            "    def test_fsm(self):\n"
            "        f = OrderFSM(); self.assertEqual(f.transition('pay'), 'PAID')\n"
            "        self.assertEqual(f.transition('cancel'), 'CANCELLED')\n"
            "        with self.assertRaises(ValueError): f.transition('ship')\n"
            "        f2 = OrderFSM('PAID'); self.assertEqual(f2.transition('ship'), 'SHIPPED')\n"
            "        with self.assertRaises(ValueError): f2.transition('cancel')\n"
        )}),
    SweTask("T7_gaia_log_extract", "Data Extraction",
        "Read logs/app.log and services.json, write report.json with keys: slowest_service, "
        "first_503_ts, affected_tenants (int count status>=500), root_cause_code (code of first 503).",
        {"services.json": '{"svc-a": {"owner": "core"}, "svc-b": {"owner": "edge"}}\n',
         "logs/app.log": (
            "2026-01-01T00:01:00Z service=svc-a tenant=t1 status=200 latency_ms=40 code=OK\n"
            "2026-01-01T00:02:00Z service=svc-b tenant=t2 status=503 latency_ms=920 code=DB_POOL_EXHAUSTED\n"
            "2026-01-01T00:03:00Z service=svc-b tenant=t3 status=500 latency_ms=310 code=UPSTREAM_ERR\n"
            "2026-01-01T00:04:00Z service=svc-a tenant=t2 status=503 latency_ms=120 code=RETRY_FAIL\n"
         )},
        {"report.json": json.dumps({
            "slowest_service": "svc-b", "first_503_ts": "2026-01-01T00:02:00Z",
            "affected_tenants": 2, "root_cause_code": "DB_POOL_EXHAUSTED",
        }) + "\n"},
        {"test_hidden_gaia.py": (
            "import json, unittest\nfrom pathlib import Path\nclass T(unittest.TestCase):\n"
            "    def test_report(self):\n"
            "        d = json.loads(Path('report.json').read_text(encoding='utf-8'))\n"
            "        self.assertEqual(d, {'slowest_service': 'svc-b', 'first_503_ts': '2026-01-01T00:02:00Z', "
            "'affected_tenants': 2, 'root_cause_code': 'DB_POOL_EXHAUSTED'})\n"
        )}),
    SweTask("T8_diff_patch_apply", "Algorithm/CLI",
        "Implement PatchConflictError and apply_hunks(original, hunks) in patcher.py where each hunk is "
        "(start_0based, old_lines, new_lines); raise PatchConflictError on mismatch without mutating original.",
        {"patcher.py": "class PatchConflictError(Exception): pass\n"
                       "def apply_hunks(original, hunks): return list(original)\n"},
        {"patcher.py": (
            "class PatchConflictError(Exception): pass\n"
            "def apply_hunks(original, hunks):\n"
            "    buf, off = list(original), 0\n"
            "    for start, old, new in hunks:\n"
            "        pos = start + off\n"
            "        if pos < 0 or buf[pos:pos + len(old)] != old: raise PatchConflictError(start)\n"
            "        buf[pos:pos + len(old)] = new; off += len(new) - len(old)\n"
            "    return buf\n"
        )},
        {"test_hidden_patcher.py": (
            "import unittest\nfrom patcher import PatchConflictError, apply_hunks\nclass T(unittest.TestCase):\n"
            "    def test_apply(self):\n"
            "        o = ['a', 'b', 'c', 'd']\n"
            "        self.assertEqual(apply_hunks(o, [(1, ['b'], ['B1', 'B2']), (3, ['d'], ['D'])]), "
            "['a', 'B1', 'B2', 'c', 'D'])\n"
            "        with self.assertRaises(PatchConflictError):\n"
            "            apply_hunks(o, [(0, ['a'], ['A']), (2, ['NO'], ['X'])])\n"
            "        self.assertEqual(o, ['a', 'b', 'c', 'd'])\n"
        )}),
)


def _write_files(ws: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        fp = ws / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")


def _init_git_repo(ws: Path) -> None:
    git = shutil.which("git") or "/usr/bin/git"
    env = {
        **os.environ, "GIT_AUTHOR_NAME": "Bench", "GIT_AUTHOR_EMAIL": "bench@example.com",
        "GIT_COMMITTER_NAME": "Bench", "GIT_COMMITTER_EMAIL": "bench@example.com",
    }
    for sub in (["init"], ["add", "."], ["commit", "-m", "starter"]):
        run_subprocess_safe([git, *sub], cwd=ws, env=env, timeout_sec=15.0)


def materialize_task(task: SweTask, workspace: Path, *, use_reference: bool = False) -> None:
    """Materialize a task workspace with starter (and optionally reference) files + git commit."""
    workspace.mkdir(parents=True, exist_ok=True)
    _write_files(workspace, task.starter_files)
    _init_git_repo(workspace)
    if use_reference:
        _write_files(workspace, task.reference_files)


def run_hidden_oracle(task: SweTask, workspace: Path, *, timeout_sec: float = 30.0) -> tuple[bool, str]:
    """Inject hidden verification tests after agent completion and run unittest."""
    t_sec = validate_timeout(timeout_sec, label="oracle_timeout")
    _write_files(workspace, task.hidden_tests)
    rc, out, err, _, timed_out = run_subprocess_safe(
        [sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test_hidden_*.py"],
        cwd=workspace, timeout_sec=t_sec,
    )
    return (rc == 0 and not timed_out), (out + "\n" + err).strip()[:600]


def _run_verkt_task(
    task: SweTask, *, model: str, agy_bin: str, oauth_file: Path | None, timeout_sec: float,
) -> dict[str, Any]:
    from verkt_plugins.runner import run_agent_task

    ws, st = Path(tempfile.mkdtemp(prefix=f"verkt-a1-{task.task_id}-")), Path(tempfile.mkdtemp(prefix="verkt-a1-st-"))
    t0 = time.perf_counter()
    try:
        materialize_task(task, ws, use_reference=False)
        res = asyncio.run(run_agent_task(
            workspace=ws, prompt=task.prompt, state_dir=st, backend="acp-agy", model=model,
            cli_bin=agy_bin, effort=None, acp_oauth_file=oauth_file, stop_gate=True,
            max_review_rounds=0, timeout_sec=timeout_sec, enable_repo_map=False, enable_lsp=False,
        ))
        passed, detail = run_hidden_oracle(task, ws, timeout_sec=30.0)
        sg_ok = bool(res.get("stop_gate_passed", False))
        return {
            "task_id": task.task_id, "passed": passed, "status": res.get("status", "UNKNOWN"),
            "stop_gate_passed": sg_ok, "total_tokens": int(res.get("total_tokens", 0)),
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error_code": res.get("error_code"), "oracle_tail": "" if passed else detail[-200:],
        }
    except Exception as exc:
        return {
            "task_id": task.task_id, "passed": False, "status": "ERROR", "stop_gate_passed": False, "total_tokens": 0,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error_code": type(exc).__name__, "oracle_tail": str(exc)[:200],
        }
    finally:
        for d in (ws, st):
            shutil.rmtree(d, ignore_errors=True)


def _run_agy_task(
    task: SweTask, *, model: str, agy_bin: str, oauth_file: Path | None, timeout_sec: float,
) -> dict[str, Any]:
    ws = Path(tempfile.mkdtemp(prefix=f"agy-a1-{task.task_id}-"))
    home, env = prepare_isolated_home("agy-a1-home-", oauth_file=oauth_file)
    try:
        materialize_task(task, ws, use_reference=False)
        cmd = [
            agy_bin, "--model", model, "--output-format", "json", "--no-server", "--disable-slash-commands",
            "--mode", "accept-edits", "--dangerously-skip-permissions", f"-p={task.prompt}",
        ]
        rc, stdout, stderr, elapsed_ms, timed_out = run_subprocess_safe(cmd, cwd=ws, env=env, timeout_sec=timeout_sec)
        try:
            usage = cast(dict[str, Any], cast(dict[str, Any], json.loads(stdout.strip())).get("usage") or {})
            tokens = int(usage.get("total_tokens", 0))
        except Exception:
            tokens = 0
        passed, detail = run_hidden_oracle(task, ws, timeout_sec=30.0)
        st = "TIMEOUT" if timed_out else ("OK" if rc == 0 else f"RC_{rc}")
        return {
            "task_id": task.task_id, "passed": passed, "status": st, "total_tokens": tokens,
            "duration_ms": round(elapsed_ms, 1), "oracle_tail": "" if passed else (detail or stderr)[-200:],
        }
    finally:
        for d in (ws, home):
            shutil.rmtree(d, ignore_errors=True)


def _summarize_runs(runs: list[dict[str, Any]], total: int) -> dict[str, Any]:
    import statistics

    passed = sum(1 for r in runs if r["passed"])
    total_tok = sum(int(r["total_tokens"]) for r in runs)
    durs_s = [float(r["duration_ms"]) / 1000.0 for r in runs]
    total_s = round(sum(durs_s), 1)
    med_s = round(statistics.median(durs_s), 1) if durs_s else 0.0
    rate = round(100.0 * passed / total, 1)
    return ok_cell(f"{passed}/{total} ({rate:.1f}%), {total_s:.1f}s, {total_tok / 1000.0:.1f}k tok", {
        "passed": passed, "total": total, "pass_rate_pct": rate,
        "total_tokens": total_tok, "total_duration_s": total_s, "median_duration_s": med_s, "tasks": runs,
    })


def run_arena1(
    *, model: str, agy_bin: str | None, oauth_file: Path | None,
    task_timeout: float, skip_live_llm: bool, reproduce_cmd: str,
) -> dict[str, Any]:
    """Execute Arena 1 (SWE / Terminal / GAIA 8-task slice)."""
    t_sec = validate_timeout(task_timeout, label="task_timeout")
    na_paid = na_cell("no free/local API key; paid provider required")
    title = "Arena 1: SWE / Terminal / GAIA (8 Tasks)"
    notes = ["Honest token accounting: Verkt acp-agy includes agy ACP host tokens; native Turn-0 tax is in Arena 2."]
    if skip_live_llm or agy_bin is None:
        cell = na_cell("skipped via --skip-live-llm" if skip_live_llm else "agy binary not found",
                       metrics={"tasks_defined": len(ARENA1_TASKS)})
        return ArenaResult("arena1_swe", title, reproduce_cmd, cell, cell, na_paid, na_paid, notes).to_dict()
    v_runs = [_run_verkt_task(t, model=model, agy_bin=agy_bin, oauth_file=oauth_file, timeout_sec=t_sec)
              for t in ARENA1_TASKS]
    a_runs = [_run_agy_task(t, model=model, agy_bin=agy_bin, oauth_file=oauth_file, timeout_sec=t_sec)
              for t in ARENA1_TASKS]
    n = len(ARENA1_TASKS)
    return ArenaResult(
        "arena1_swe", title, reproduce_cmd, _summarize_runs(v_runs, n), _summarize_runs(a_runs, n),
        na_paid, na_paid, notes,
    ).to_dict()

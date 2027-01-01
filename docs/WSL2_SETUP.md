# Verkt on Windows 11 + WSL2 — Setup & Dogfooding Guide

Run Verkt locally on a Windows 11 + WSL2 workstation with Telegram control, OS sandboxing, and optional Windows Bridge (`--enable-win-ops`) + `skydesk` GUI automation.

## 1. Prerequisites

- **Windows 11** with **WSL2** (Ubuntu 22.04 or 24.04)
- **Python 3.12+** (or [`uv`](https://docs.astral.sh/uv/)) inside WSL2
- **`bubblewrap`** for verified Linux namespace isolation:
  ```bash
  sudo apt-get update && sudo apt-get install -y bubblewrap
  bwrap --ro-bind / / /bin/true
  ```
- **Optional `systemd=true` in `/etc/wsl.conf`** (enables user service autostart):
  ```ini
  [boot]
  systemd=true
  ```
  Apply from Windows PowerShell: `wsl --shutdown`, then reopen Ubuntu.

## 2. One-Command Install

Preview all planned actions without modifying any files:

```bash
bash scripts/install_wsl.sh --dry-run --enable-win-ops
```

Run the idempotent installer (safe to re-run; never overwrites existing `topics.json` or `verkt.env`):

```bash
bash scripts/install_wsl.sh --enable-win-ops
```

Useful flags:
- `--state-dir PATH` — custom state directory (default: `~/.local/state/verkt`, `chmod 700`)
- `--workspace PATH` — default workspace directory (must not overlap `--state-dir`)
- `--non-interactive` — never prompt on stdin
- `--skip-venv` — reuse an existing `.venv` without network access

## 3. Telegram Bot Setup

1. Create a bot with `@BotFather` in Telegram and copy the bot token (`TELEGRAM_BOT_TOKEN`).
2. Find your numeric Telegram user ID (e.g. via `@userinfobot`).
3. Edit `~/.local/state/verkt/verkt.env` (`chmod 600`, kept outside your workspace):
   ```bash
   VERKT_TG_BOT_TOKEN="<your-botfather-token>"
   VERKT_TG_ALLOWED_USER_IDS="<your-numeric-user-id>"
   VERKT_EFFORT="low"
   ```
4. Review `~/.local/state/verkt/topics.json` to map Telegram chats/threads to workspaces:
   ```json
   {
     "topics": [
       {
         "topic_id": "default",
         "workspace": "/home/<user>/workspace",
         "memory_namespace": "tg:topic:default",
         "readonly": false,
         "allow_network": false,
         "enable_host_ops": false
       }
     ]
   }
   ```
5. Start the bot:
   - With `systemd`: `systemctl --user daemon-reload && systemctl --user enable --now verkt-bot.service`
   - Without `systemd`: run `~/.local/state/verkt/start-verkt.sh` or register the printed `schtasks.exe` logon task.

## 4. Windows Bridge (`--enable-win-ops`) & Optional `skydesk`

Passing `--enable-win-ops` enables the `win.*` plugin suite from WSL2 via `powershell.exe` (strict `exec`, zero `shell=True`) and optional local `skydesk` daemon connectivity.

For optional GUI automation (`skydesk`), configure in `~/.local/state/verkt/verkt.env` or `OwnerKeyStore` (`0600` file outside workspace, never logged or exposed to prompts):

```bash
VERKT_WIN_HOST_IP="<wsl-windows-host-ip>"   # optional RFC1918/loopback host IP
SKYDESK_URL="http://127.0.0.1:8787"          # local or validated WSL2 host only
SKYDESK_TOKEN="<bearer-token>"               # bearer token (or via OwnerKeyStore 'skydesk')
```

`SkydeskClient` refuses public internet targets, disables redirects, and fails closed when the daemon is unreachable.

## 5. Security Model

### Tool Risk Tiers

| Category | Tools | Approval Policy | Safeguards |
|---|---|---|---|
| **Read-Only (`RO`)** | `win.processes`, `win.disks`, `win.windows`, `win.sysinfo`, `win.clipboard_read`, `win.skydesk_screenshot`, `win.skydesk_ui_tree` | No `/approve` required | Bounded output; `win.clipboard_read` capped at 16 KiB + `clean_cut_redact()` + untrusted taint |
| **External / Mutating (`TIER3_EXTERNAL`)** | `win.powershell`, `win.launch_app`, `win.toast`, `win.chrome_cdp`, `win.skydesk_click`, `win.skydesk_type`, `win.skydesk_hotkey` | Mandatory `OwnerMandate` inline `/approve` | Zero `shell=True`; allowlisted apps for `launch_app`; static XML template for `toast`; `deny_paths` scan |

### Hard-Blocked `deny_paths`

Windows and `/mnt/<drive>/` paths are normalized (stripping `\\?\`, resolving `..`, blocking UNC shares and NTFS Alternate Data Streams) and hard-blocked for sensitive locations:

- User secrets & credentials: `AppData`, `.ssh`, `.aws`, `.kube`, `.gnupg`, `.docker`, `NTUSER.DAT`, `SAM`, `System32/config`, `Credential`
- Browser profiles & cookies: `Google/Chrome/User Data`, `Microsoft/Edge/User Data`, `BraveSoftware/Brave-Browser/User Data`, `Mozilla/Firefox/Profiles`, `Cookies`, `Login Data`, `Web Data`, `Local State`

### Honest `BoundaryFacts` on WSL2

Verkt probes sandboxes in order: `bwrap` -> Linux `Landlock` -> `seatbelt` -> `WSL2-profile`.
- When `bwrap` user namespaces succeed, `BoundaryFacts` reports verified FS/net/PID isolation.
- When user namespaces are unavailable, Verkt falls back to `Landlock` (`fs_isolation=VERIFIED`, `net/pid=UNKNOWN`) or `WSL2-profile` (`PARTIAL`), and **never** claims full `VERIFIED` isolation. Strict mode fails closed (`SandboxUnavailableError`) if isolation requirements are not met.

## 6. Fast Rollback (`< 60s`)

Stop the bot and disable Windows ops immediately:

```bash
# 1. Stop background service (systemd) or kill process
systemctl --user disable --now verkt-bot.service 2>/dev/null || pkill -f verkt-telegram || true

# 2. Remove systemd unit (if installed)
rm -f ~/.config/systemd/user/verkt-bot.service
systemctl --user daemon-reload 2>/dev/null || true

# 3. Remove Windows Task Scheduler job (if created from PowerShell / cmd)
# schtasks.exe /Delete /TN "VerktBot" /F

# 4. Optional: remove state dir (tokens, topics.json, SQLite DB)
rm -rf ~/.local/state/verkt
```

To keep Telegram running without Windows Bridge, simply re-run `bash scripts/install_wsl.sh` **without** `--enable-win-ops` and restart the service.

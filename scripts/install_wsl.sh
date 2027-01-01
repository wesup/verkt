#!/usr/bin/env bash
set -euo pipefail

# Verkt WSL2 idempotent installer (MIT licensed).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/verkt"
WORKSPACE=""
DRY_RUN=0 ENABLE_WIN_OPS=0 NON_INTERACTIVE=0 SKIP_VENV=0

usage() {
  cat <<'EOF'
Usage: install_wsl.sh [OPTIONS]
  --dry-run             Print planned actions without creating/modifying files
  --enable-win-ops      Enable Windows Bridge (--enable-win-ops) in autostart
  --non-interactive     Never prompt on stdin
  --state-dir PATH      State dir (default: ${XDG_STATE_HOME:-$HOME/.local/state}/verkt)
  --workspace PATH      Workspace dir (default: repo dir or $HOME/workspace)
  --repo-dir PATH       Verkt repo dir (default: script parent dir)
  --skip-venv           Skip .venv creation and pip install
  -h, --help            Show this help message
EOF
}

log()  { printf '[verkt-install] %s\n' "$*"; }
warn() { printf '[verkt-install][warn] %s\n' "$*" >&2; }
die()  { printf '[verkt-install][error] %s\n' "$*" >&2; exit 2; }
req_val() { [[ -n "${2:-}" && "${2:-}" != --* ]] || die "$1 requires a non-empty path value"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --enable-win-ops) ENABLE_WIN_OPS=1; shift ;;
    --non-interactive) NON_INTERACTIVE=1; shift ;;
    --skip-venv) SKIP_VENV=1; shift ;;
    --state-dir) req_val "$1" "${2:-}"; STATE_DIR="$2"; shift 2 ;;
    --workspace) req_val "$1" "${2:-}"; WORKSPACE="$2"; shift 2 ;;
    --repo-dir)  req_val "$1" "${2:-}"; REPO_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1 (use --help for usage)" ;;
  esac
done

if [[ -z "$WORKSPACE" ]]; then
  [[ -d "$REPO_DIR" ]] && WORKSPACE="$REPO_DIR" || WORKSPACE="$HOME/workspace"
fi

VENV_DIR="$REPO_DIR/.venv"
WIN_OPS_FLAG=""
(( ENABLE_WIN_OPS )) && WIN_OPS_FLAG=" --enable-win-ops"

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  printf '%s' "$s"
}

atomic_write() {
  local target="$1" mode="$2" content="$3" tmp
  tmp="$(mktemp "$(dirname "$target")/.verkt.tmp.XXXXXX")"
  printf '%s' "$content" > "$tmp"
  chmod "$mode" "$tmp"
  mv -f "$tmp" "$target"
}

# Step 1: Environment & WSL2 detection + Python >= 3.12 check
log "Step 1/7: Checking environment (repo=$REPO_DIR, workspace=$WORKSPACE, state=$STATE_DIR)"
if [[ -r /proc/version ]] && grep -qiE 'microsoft|wsl' /proc/version; then
  log "Detected WSL2 Linux kernel."
else
  log "Non-WSL Linux environment detected (portable Linux mode)."
fi

PYTHON_BIN="$(command -v python3 || true)"
if [[ -n "$PYTHON_BIN" ]] && "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
  log "Python check OK: $("$PYTHON_BIN" --version 2>&1)"
elif (( DRY_RUN || SKIP_VENV )); then
  warn "Python >= 3.12 is required (install python3.12 or uv)."
else
  die "Python >= 3.12 is required. Install python3.12 or uv first."
fi

# Step 2: Create/update .venv and editable install
log "Step 2/7: Virtualenv & editable package install"
if (( SKIP_VENV )); then
  log "[skip] Skipping .venv creation/install (--skip-venv)"
elif (( DRY_RUN )); then
  if command -v uv >/dev/null 2>&1; then
    log "[dry-run] uv venv \"$VENV_DIR\" && uv pip install --python \"$VENV_DIR/bin/python\" -e \"$REPO_DIR\""
  else
    log "[dry-run] \"$PYTHON_BIN\" -m venv \"$VENV_DIR\" && \"$VENV_DIR/bin/pip\" install -e \"$REPO_DIR\""
  fi
elif command -v uv >/dev/null 2>&1; then
  [[ -d "$VENV_DIR" ]] || uv venv "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" -e "$REPO_DIR"
else
  [[ -d "$VENV_DIR" ]] || "$PYTHON_BIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install -e "$REPO_DIR"
fi

# Step 3: Check bubblewrap (bwrap) & live userns probe
log "Step 3/7: Checking bubblewrap (bwrap) sandbox"
if command -v bwrap >/dev/null 2>&1; then
  if (( DRY_RUN )); then
    log "[dry-run] Would run live userns probe: bwrap --ro-bind / / /bin/true"
  elif timeout --foreground -k 2 5 bwrap --ro-bind / / /bin/true >/dev/null 2>&1; then
    log "bwrap live userns probe: OK"
  else
    warn "bwrap found but userns probe failed (check kernel.unprivileged_userns_clone or AppArmor)."
  fi
else
  warn "bubblewrap (bwrap) not found. Install with: sudo apt-get update && sudo apt-get install -y bubblewrap"
fi

# Step 4: Check acp-agy (agy) & OAuth guidance
log "Step 4/7: Checking acp-agy CLI & OAuth configuration"
ACP_BIN="${VERKT_ACP_BIN:-agy}"
if command -v "$ACP_BIN" >/dev/null 2>&1; then
  log "Found ACP CLI binary: $(command -v "$ACP_BIN")"
else
  log "Optional ACP CLI '$ACP_BIN' not found on PATH (skip if using cli-gemini/cli-claude/API)."
fi
log "For acp-agy, store OAuth JSON outside workspace (chmod 600) and set VERKT_ACP_OAUTH_FILE."

# Step 5: State dir (0700) & idempotent config templates (never overwrite existing files)
log "Step 5/7: Preparing state directory & config templates"
TOPICS_FILE="$STATE_DIR/topics.json"
ENV_FILE="$STATE_DIR/verkt.env"

if (( DRY_RUN )); then
  log "[dry-run] mkdir -p \"$STATE_DIR\" && chmod 700 \"$STATE_DIR\""
  [[ -e "$TOPICS_FILE" ]] && log "[dry-run][skip] preserve $TOPICS_FILE" || log "[dry-run] write $TOPICS_FILE"
  [[ -e "$ENV_FILE" ]] && log "[dry-run][skip] preserve $ENV_FILE" || log "[dry-run] write $ENV_FILE (chmod 600)"
else
  mkdir -p "$STATE_DIR" && chmod 700 "$STATE_DIR"
  if [[ -e "$TOPICS_FILE" ]]; then
    log "[skip] Preserving existing $TOPICS_FILE"
  else
    WS_JSON="$(json_escape "$WORKSPACE")"
    TOPICS_CONTENT="$(cat <<EOF
{
  "topics": [
    {
      "topic_id": "default",
      "workspace": "$WS_JSON",
      "memory_namespace": "tg:topic:default",
      "readonly": false,
      "allow_network": false,
      "enable_host_ops": false
    }
  ]
}
EOF
)"
    atomic_write "$TOPICS_FILE" 600 "${TOPICS_CONTENT}"$'\n'
    log "Created $TOPICS_FILE"
  fi

  if [[ -e "$ENV_FILE" ]]; then
    log "[skip] Preserving existing $ENV_FILE"
  else
    ENV_CONTENT="$(cat <<'EOF'
# Verkt Telegram & WSL2 runtime environment (chmod 600).
VERKT_TG_BOT_TOKEN=""
VERKT_TG_ALLOWED_USER_IDS=""
VERKT_EFFORT="low"
# Optional ACP backend: VERKT_ACP_BIN="agy", VERKT_ACP_OAUTH_FILE="$HOME/.local/state/verkt/acp_oauth.json"
# Optional Windows Bridge / skydesk: VERKT_WIN_HOST_IP="", SKYDESK_URL="http://127.0.0.1:8787", SKYDESK_TOKEN=""
EOF
)"
    atomic_write "$ENV_FILE" 600 "${ENV_CONTENT}"$'\n'
    log "Created $ENV_FILE (chmod 600)"
  fi
fi

# Step 6: Autostart setup (systemd user unit vs fallback launcher + Task Scheduler)
log "Step 6/7: Configuring autostart (enable_win_ops=$ENABLE_WIN_OPS)"
EXEC_CMD="$VENV_DIR/bin/verkt-telegram --workspace \"$WORKSPACE\" --state-dir \"$STATE_DIR\" --topics-config \"$TOPICS_FILE\"${WIN_OPS_FLAG}"

if [[ -d /run/systemd/system ]]; then
  UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
  UNIT_FILE="$UNIT_DIR/verkt-bot.service"
  UNIT_CONTENT="$(cat <<EOF
[Unit]
Description=Verkt Telegram Bot (WSL2)
After=network-online.target

[Service]
Type=simple
EnvironmentFile=$ENV_FILE
ExecStart=$EXEC_CMD
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
)"
  if (( DRY_RUN )); then
    log "[dry-run] write systemd user unit $UNIT_FILE"
    log "[dry-run] ExecStart=$EXEC_CMD"
  else
    mkdir -p "$UNIT_DIR"
    atomic_write "$UNIT_FILE" 644 "${UNIT_CONTENT}"$'\n'
    log "Wrote systemd user unit: $UNIT_FILE"
  fi
  log "Enable with: systemctl --user daemon-reload && systemctl --user enable --now verkt-bot.service"
else
  LAUNCHER="$STATE_DIR/start-verkt.sh"
  LAUNCHER_CONTENT="$(cat <<EOF
#!/usr/bin/env bash
set -euo pipefail
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a
exec $EXEC_CMD
EOF
)"
  if (( DRY_RUN )); then
    log "[dry-run] write launcher $LAUNCHER (chmod 700)"
    log "[dry-run] Exec: $EXEC_CMD"
  else
    atomic_write "$LAUNCHER" 700 "${LAUNCHER_CONTENT}"$'\n'
    log "Wrote fallback launcher: $LAUNCHER (chmod 700)"
  fi
  log "systemd not detected. Start via Windows Task Scheduler:"
  log "  schtasks.exe /Create /TN \"VerktBot\" /SC ONLOGON /TR \"wsl.exe -e $LAUNCHER\" /F"
  log "Or run manually / from ~/.bashrc: $LAUNCHER"
fi

# Step 7: Post-install smoke check
log "Step 7/7: Post-install smoke check"
if (( DRY_RUN )); then
  log "[dry-run] Would run: \"$VENV_DIR/bin/verkt\" --help"
  log "[dry-run] Would run: \"$VENV_DIR/bin/python\" -m verkt_plugins.sandbox_platforms --probe"
else
  if [[ -x "$VENV_DIR/bin/verkt" ]]; then
    "$VENV_DIR/bin/verkt" --help >/dev/null && log "Smoke check OK: verkt --help"
  else
    warn "Skipping verkt --help smoke check ($VENV_DIR/bin/verkt not present)"
  fi
  if [[ -x "$VENV_DIR/bin/python" ]]; then
    if "$VENV_DIR/bin/python" -m verkt_plugins.sandbox_platforms --probe >/dev/null 2>&1; then
      log "Smoke check OK: sandbox_platforms --probe"
    else
      warn "sandbox_platforms --probe unavailable or degraded (non-fatal during install)"
    fi
  fi
fi

log "Done (non_interactive=$NON_INTERACTIVE, dry_run=$DRY_RUN, enable_win_ops=$ENABLE_WIN_OPS)."

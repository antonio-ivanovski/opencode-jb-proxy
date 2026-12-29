#!/usr/bin/env bash
# Install or update opencode-jb-proxy.
#
# Copies the proxy into ~/.local/share/opencode-jb-proxy (override with OPENCODE_JB_HOME),
# creates config.json/prompt.md/token if missing, and on macOS registers a launchd user
# agent (ai.opencode.jb-proxy). Existing config.json, prompt.md and secrets are kept.
#
# Usage: ./install.sh [--no-service]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${OPENCODE_JB_HOME:-$HOME/.local/share/opencode-jb-proxy}"
PYTHON="${PYTHON:-$(command -v python3 || true)}"
SERVICE=1

for arg in "$@"; do
  case "$arg" in
    --no-service) SERVICE=0 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ -z "$PYTHON" ]; then
  echo "python3 is required" >&2
  exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
  echo "Python 3.9+ is required (found: $("$PYTHON" --version 2>&1))" >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
chmod 700 "$INSTALL_DIR" 2>/dev/null || true
install -m 0755 "$REPO_DIR/jbproxy.py" "$INSTALL_DIR/jbproxy.py"
install -m 0644 "$REPO_DIR/test_jbproxy.py" "$INSTALL_DIR/test_jbproxy.py"

if [ ! -f "$INSTALL_DIR/prompt.md" ]; then
  install -m 0644 "$REPO_DIR/prompt.md" "$INSTALL_DIR/prompt.md"
  echo "installed prompt.md (edit it to change the system prompt sent upstream)"
fi
if [ ! -f "$INSTALL_DIR/config.json" ]; then
  install -m 0600 "$REPO_DIR/config.example.json" "$INSTALL_DIR/config.json"
  echo "created config.json from config.example.json"
fi

# Shared bearer token for local clients (OpenCode reads it via {file:...}); created 0600.
INSTALL_DIR="$INSTALL_DIR" PYTHONPATH="$INSTALL_DIR" "$PYTHON" -c \
  'import os, jbproxy; jbproxy.ensure_token(os.path.join(os.environ["INSTALL_DIR"], "token"))'
chmod 600 "$INSTALL_DIR/token"

if [ ! -s "$INSTALL_DIR/upstream.key" ] && [ -z "${AI_GATEWAY_API_KEY:-}" ] && [ -z "${OPENCODE_API_KEY:-}" ] && [ -z "${JB_API_KEY:-}" ]; then
  echo "note: no upstream key found yet."
  echo "      put your upstream API key in $INSTALL_DIR/upstream.key (chmod 600)"
  echo "      or export the env var named in $INSTALL_DIR/config.json (upstream.api_key_env)."
fi

PORT="$(INSTALL_DIR="$INSTALL_DIR" "$PYTHON" -c \
  'import json, os; c = json.load(open(os.path.join(os.environ["INSTALL_DIR"], "config.json"))); print(int(c.get("port", 8790)))')"

if [ "$SERVICE" = 1 ] && [ "$(uname -s)" = "Darwin" ]; then
  PLIST="$HOME/Library/LaunchAgents/ai.opencode.jb-proxy.plist"
  mkdir -p "$HOME/Library/LaunchAgents"
  cat > "$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>ai.opencode.jb-proxy</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PYTHON</string>
    <string>$INSTALL_DIR/jbproxy.py</string>
    <string>--config</string>
    <string>$INSTALL_DIR/config.json</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$INSTALL_DIR</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ProcessType</key>
  <string>Background</string>
  <key>StandardOutPath</key>
  <string>$INSTALL_DIR/proxy.log</string>
  <key>StandardErrorPath</key>
  <string>$INSTALL_DIR/proxy.log</string>
</dict>
</plist>
PLIST_EOF
  chmod 644 "$PLIST"
  launchctl bootout "gui/$(id -u)/ai.opencode.jb-proxy" >/dev/null 2>&1 || true
  sleep 0.2
  launchctl bootstrap "gui/$(id -u)" "$PLIST"
  sleep 0.8
  STATE="$(launchctl print "gui/$(id -u)/ai.opencode.jb-proxy" 2>/dev/null | awk '/state =/{print $3; exit}')"
  echo "installed to $INSTALL_DIR"
  echo "launchd agent ai.opencode.jb-proxy: ${STATE:-unknown}"
  if command -v curl >/dev/null 2>&1; then
    echo "health: $(curl -s -m 5 "http://127.0.0.1:$PORT/health" || echo 'no response yet (check proxy.log)')"
  fi
  echo
  echo "OpenCode: add the jb-vercel provider from examples/opencode-provider.jsonc to"
  echo "~/.config/opencode/opencode.jsonc and select jb-vercel/deepseek-v4.1-flash-jb."
  echo "Manage the service: launchctl kickstart -k gui/\$(id -u)/ai.opencode.jb-proxy"
else
  echo "installed to $INSTALL_DIR"
  echo "run it with:"
  echo "  python3 \"$INSTALL_DIR/jbproxy.py\" --config \"$INSTALL_DIR/config.json\""
fi

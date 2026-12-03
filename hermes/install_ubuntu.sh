#!/usr/bin/env bash
set -euo pipefail

# One-command Ubuntu VPS bootstrap for Hermes Agent + Telegram + skills_bot_ai
REPO_URL="https://github.com/Zakz-beep/skills_bot_ai.git"
REPO_DIR="$HOME/skills_bot_ai"
HERMES_HOME="$HOME/.hermes"

echo "==> 1. Installing system packages (git, curl, python3-venv)..."
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y git curl python3 python3-venv python3-pip
fi

echo "==> 2. Cloning/updating skills_bot_ai in $REPO_DIR..."
if [ -d "$REPO_DIR/.git" ]; then
  git -C "$REPO_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$REPO_DIR"
fi

echo "==> 3. Creating Python venv & installing quant dependencies..."
python3 -m venv "$REPO_DIR/.venv"
"$REPO_DIR/.venv/bin/pip" install --upgrade pip
"$REPO_DIR/.venv/bin/pip" install numpy pandas requests scipy

echo "==> 4. Running unit tests..."
(cd "$REPO_DIR" && "$REPO_DIR/.venv/bin/python" -m unittest discover -p "test_*.py" -v)

echo "==> 5. Installing Hermes Agent (if not present)..."
if ! command -v hermes >/dev/null 2>&1; then
  curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> 6. Installing Hermes personalization & Telegram config..."
mkdir -p "$HERMES_HOME/memories" "$HERMES_HOME/skills"

if [ ! -f "$HERMES_HOME/config.yaml" ]; then
  cp "$REPO_DIR/hermes/config.ubuntu.yaml.template" "$HERMES_HOME/config.yaml"
  echo "[OK] Installed $HERMES_HOME/config.yaml"
else
  echo "[SKIP] $HERMES_HOME/config.yaml already exists"
fi

if [ ! -f "$HERMES_HOME/SOUL.md" ]; then
  cp "$REPO_DIR/hermes/SOUL.ubuntu.md" "$HERMES_HOME/SOUL.md"
  echo "[OK] Installed $HERMES_HOME/SOUL.md"
else
  echo "[SKIP] $HERMES_HOME/SOUL.md already exists"
fi

if [ ! -f "$HERMES_HOME/memories/USER.md" ]; then
  cp "$REPO_DIR/hermes/USER.md" "$HERMES_HOME/memories/USER.md"
  echo "[OK] Installed $HERMES_HOME/memories/USER.md"
else
  echo "[SKIP] $HERMES_HOME/memories/USER.md already exists"
fi

if [ ! -f "$HERMES_HOME/.env" ]; then
  cp "$REPO_DIR/hermes/.env.telegram.example" "$HERMES_HOME/.env"
  chmod 600 "$HERMES_HOME/.env"
  echo "[OK] Created $HERMES_HOME/.env (chmod 600)"
else
  echo "[SKIP] $HERMES_HOME/.env already exists"
fi

for skill_dir in "$REPO_DIR"/skills/*; do
  [ -d "$skill_dir" ] || continue
  name="$(basename "$skill_dir")"
  mkdir -p "$HERMES_HOME/skills/$name"
  cp "$skill_dir/SKILL.md" "$HERMES_HOME/skills/$name/SKILL.md"
  echo "[OK] Synced skill: $name"
done

echo "==> 7. Enabling systemd linger & installing Hermes gateway service..."
if command -v loginctl >/dev/null 2>&1; then
  sudo loginctl enable-linger "$USER" || true
fi
if command -v hermes >/dev/null 2>&1; then
  hermes gateway install || true
fi

echo ""
echo "============================================================"
echo "Setup complete! Next steps on your Ubuntu VPS:"
echo "  1. Fill in your keys in ~/.hermes/.env :"
echo "     nano ~/.hermes/.env"
echo "     (Set TELEGRAM_BOT_TOKEN, TELEGRAM_ALLOWED_USERS, TELEGRAM_HOME_CHANNEL, and LLM key)"
echo "  2. Start the 24/7 Telegram bot service:"
echo "     hermes gateway start"
echo "  3. Check status & logs:"
echo "     hermes gateway status"
echo "============================================================"

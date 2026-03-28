#!/bin/bash
# MR_X Tournament Deployment Script
# Run this from: /Users/michael/conductor/workspaces/gomoku_bot/surabaya/mr_x/
#
# This registers MR_X on the TOURNAMENT server (port 10201)
# and starts the bot process. The bot connects and waits for games.
# Judges will force-match games via the server UI.

set -e

VENV="$(pwd)/.venv/bin/python3"
SERVER="http://108.81.9.145:10201"
WS_SERVER="ws://108.81.9.145:10201/ws"
BOT_NAME="MR_X"

echo "=== MR_X Tournament Deployment ==="
echo "Server: $SERVER"
echo ""

# Step 1: Register
echo "Registering $BOT_NAME..."
RESULT=$(curl -s -X POST "${SERVER}/register?username=${BOT_NAME}&is_bot=true")
echo "Response: $RESULT"

TOKEN=$(echo "$RESULT" | python3 -c "import sys,json; print(json.load(sys.stdin)['token'])")
echo "Token: $TOKEN"

# Step 2: Write config
cat > config.json << EOF
{
    "server_url": "$WS_SERVER",
    "username": "$BOT_NAME",
    "token": "$TOKEN"
}
EOF
echo "Config written to config.json"

# Step 3: Verify engine
echo ""
echo "Testing engine..."
$VENV -c "
import engine_wrapper as engine
board = [[0]*19 for _ in range(19)]
board[9][9] = 1; board[9][10] = 2; board[10][9] = 1
r = engine.analyze(board, 2, 3000)
nps = r.nodes / (r.elapsed_ms / 1000) if r.elapsed_ms > 0 and r.nodes > 0 else 0
print(f'Engine OK: depth={r.depth}, nps={nps:.0f}, score={r.score}')
"

# Step 4: Launch bot (foreground so you can see output)
echo ""
echo "Launching MR_X on tournament server..."
echo "Bot will connect and wait for games. Judges force-match via UI."
echo "Press Ctrl+C to stop."
echo ""
$VENV -u bot.py

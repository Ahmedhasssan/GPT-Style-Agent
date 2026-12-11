#!/usr/bin/env bash
# Serve the MLX models from ~/.cache/huggingface/hub as an OpenAI-compatible API,
# so Open WebUI can use them next to the Ollama models.
#
#   ./mlx_server.sh start    # start in the background (port 8081)
#   ./mlx_server.sh status   # running? which models are offered?
#   ./mlx_server.sh stop | restart | logs
#
# Open WebUI (one-time): Admin Panel > Settings > Connections > OpenAI API > "+"
#   URL: http://host.docker.internal:8081/v1     Key: mlx (any text)
#
# Every MLX model in the Hugging Face cache shows up; the server loads the one a chat
# asks for and swaps it out when you pick another (one model in memory at a time).
set -euo pipefail
cd "$(dirname "$0")"

PORT=8081
VENV="$HOME/Documents/LLM_testing/.venv"   # has mlx-lm installed
LOG="$PWD/mlx_server.log"
PIDFILE="$PWD/.mlx_server.pid"

running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

start() {
  if running; then echo "already running (pid $(cat "$PIDFILE"))"; return; fi
  [[ -x "$VENV/bin/mlx_lm.server" ]] || { echo "mlx-lm not found in $VENV" >&2; exit 1; }
  # HF_HUB_OFFLINE: only serve what is already downloaded, no network calls.
  # Defaults suit chat (mlx_lm's own defaults are temp 0 and 512 tokens); Open WebUI
  # sends its own values when you set them per model or per chat.
  HF_HUB_OFFLINE=1 nohup "$VENV/bin/mlx_lm.server" --port "$PORT" \
    --temp 0.7 --top-p 0.8 --max-tokens 4096 >"$LOG" 2>&1 &
  echo $! >"$PIDFILE"
  printf "starting"
  for _ in $(seq 1 30); do
    if curl -s -m 1 "localhost:$PORT/v1/models" >/dev/null; then echo " ready on http://localhost:$PORT/v1"; return; fi
    printf "."; sleep 1
  done
  echo; echo "did not start; see $LOG" >&2; exit 1
}

stop() {
  if running; then kill "$(cat "$PIDFILE")"; rm -f "$PIDFILE"; echo "stopped"; else echo "not running"; fi
}

status() {
  if running; then
    echo "MLX server: running (pid $(cat "$PIDFILE")) on http://localhost:$PORT/v1"
    echo "Models offered:"
    curl -s "localhost:$PORT/v1/models" | grep -o '"id": "[^"]*"' | sed 's/"id": "\(.*\)"/  \1/'
  else
    echo "MLX server: not running (./mlx_server.sh start)"
  fi
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  logs) tail -n 50 -f "$LOG" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac

#!/usr/bin/env bash
# Manage Open WebUI (Docker) talking to the native Ollama app on this Mac.
#
#   ./webui.sh start     # create/start the container, wait until healthy, open the browser
#   ./webui.sh status    # container, Ollama, and what models the UI can see
#   ./webui.sh stop | restart | logs
#   ./webui.sh update    # pull the newest image and recreate (chats/settings are kept)
#
# Ollama runs natively (not in Docker) so it can use the Apple GPU via Metal; a Linux
# container on macOS has no GPU access. Only the web UI runs in Docker.
set -euo pipefail

NAME="open-webui"
IMAGE="ghcr.io/open-webui/open-webui:main"
PORT=3000
URL="http://localhost:$PORT"

# Docker Desktop installs its CLI here; it is often missing from PATH
export PATH="$HOME/.docker/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"

say() { printf "\033[1;34m==> %s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m!!  %s\033[0m\n" "$*"; }

need_docker() {
  if ! docker info >/dev/null 2>&1; then
    say "Starting Docker Desktop"
    open -a Docker
    for _ in $(seq 1 60); do docker info >/dev/null 2>&1 && return; sleep 2; done
    echo "Docker Desktop did not start" >&2; exit 1
  fi
}

need_ollama() {
  if ! curl -s -m 3 localhost:11434/api/version >/dev/null; then
    say "Starting the Ollama app"
    open -a Ollama
    for _ in $(seq 1 30); do curl -s -m 2 localhost:11434/api/version >/dev/null && return; sleep 1; done
    warn "Ollama is not answering on localhost:11434; the UI will show no models"
  fi
}

create() {
  # same as the original docker run command; data lives in the open-webui volume
  docker run -d -p "$PORT:8080" --add-host=host.docker.internal:host-gateway \
    -v open-webui:/app/backend/data --name "$NAME" --restart always "$IMAGE" >/dev/null
}

wait_healthy() {
  printf "waiting for the UI"
  for _ in $(seq 1 90); do
    if curl -s -m 2 -o /dev/null -w "%{http_code}" "$URL" | grep -q 200; then echo " ready"; return; fi
    printf "."; sleep 2
  done
  echo; warn "UI not ready yet; check ./webui.sh logs"
}

status() {
  echo "Ollama (native): $(curl -s -m 3 localhost:11434/api/version || echo 'not running')"
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    docker ps -a --filter "name=^${NAME}$" --format "Container: {{.Status}} | {{.Ports}}"
    # the UI sees exactly Ollama's model list, as long as the container can reach it
    if docker exec "$NAME" sh -c 'curl -s -m 3 http://host.docker.internal:11434/api/version' >/dev/null 2>&1; then
      echo "Container -> Ollama: connected. Models in the UI:"
      ollama list | sed 's/^/  /'
    else
      warn "the container cannot reach Ollama at host.docker.internal:11434"
    fi
  else
    echo "Container: not created (run ./webui.sh start)"
  fi
  if curl -s -m 2 localhost:8081/v1/models >/dev/null; then
    echo "MLX server: running on :8081 (details: ./mlx_server.sh status)"
  else
    echo "MLX server: not running (optional: ./mlx_server.sh start)"
  fi
  echo "UI: $URL"
}

case "${1:-status}" in
  start)
    need_docker; need_ollama
    if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then docker start "$NAME" >/dev/null; else create; fi
    wait_healthy; open "$URL" ;;
  stop)    need_docker; docker stop "$NAME" ;;
  restart) need_docker; docker restart "$NAME" >/dev/null; wait_healthy ;;
  logs)    need_docker; docker logs --tail 100 -f "$NAME" ;;
  update)
    need_docker
    say "Pulling $IMAGE"; docker pull "$IMAGE"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    create; wait_healthy ;;
  status)  need_docker; status ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac

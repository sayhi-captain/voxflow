#!/usr/bin/env bash
# voxflow.sh - Build Docker images and manage the voxflow-server + inference-worker lifecycle.
#
# Usage:
#   ./scripts/voxflow.sh build [--no-cache] [--no-onnx] [--no-silero] [--no-models] [--no-prune]
#   ./scripts/voxflow.sh start
#   ./scripts/voxflow.sh stop [--no-prune]
#   ./scripts/voxflow.sh restart [--no-prune]
#   ./scripts/voxflow.sh rebuild [--no-cache] [--no-onnx] [--no-silero] [--no-models] [--no-prune]
#   ./scripts/voxflow.sh prune [--all]
#   ./scripts/voxflow.sh status
#   ./scripts/voxflow.sh logs [service]
#   ./scripts/voxflow.sh baseline
#   ./scripts/voxflow.sh local-start
#   ./scripts/voxflow.sh local-stop
#   ./scripts/voxflow.sh local-status

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COMPOSE_FILE="${ROOT_DIR}/docker-compose.yml"
ENV_FILE="${ROOT_DIR}/.env"
RUN_DIR="${ROOT_DIR}/out/run"
WORKER_PID_FILE="${RUN_DIR}/infer-worker.pid"
BC_WORKER_PID_FILE="${RUN_DIR}/infer-worker-bc.pid"
SERVER_PID_FILE="${RUN_DIR}/voxflow-server.pid"
LOCAL_SOCK="${VOXFLOW_INFER_SOCKET:-${RUN_DIR}/infer.sock}"
LOCAL_BC_SOCK="${VOXFLOW_INFER_BC_SOCKET:-${RUN_DIR}/infer-bc.sock}"
COMPOSE_PROJECT="${COMPOSE_PROJECT_NAME:-$(basename "$ROOT_DIR" | tr '[:upper:]' '[:lower:]')}"

log()  { printf '[voxflow] %s\n' "$*"; }
warn() { printf '[voxflow][WARN] %s\n' "$*" >&2; }
die()  { printf '[voxflow][ERROR] %s\n' "$*" >&2; exit 1; }

load_env() {
  if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
  fi
}

detect_compose() {
  if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
    COMPOSE_CMD=(docker compose -f "$COMPOSE_FILE")
  elif command -v docker-compose >/dev/null 2>&1; then
    COMPOSE_CMD=(docker-compose -f "$COMPOSE_FILE")
  else
    die "docker compose not found; install Docker Desktop or Docker Engine first."
  fi
}

require_docker_daemon() {
  detect_compose
  if ! docker info >/dev/null 2>&1; then
    die "Docker daemon is not running; start Docker first."
  fi
}

wait_http_health() {
  local port="${VOXFLOW_PORT:-8080}"
  local scheme="http"
  local endpoint="${scheme}://127.0.0.1:${port}/healthz"
  local tries=30
  log "Waiting for voxflow-server health check (127.0.0.1:${port}/healthz) ..."
  for ((i = 1; i <= tries; i++)); do
    if curl -fsS "$endpoint" >/dev/null 2>&1; then
      log "Service is ready: 127.0.0.1:${port}"
      return 0
    fi
    sleep 1
  done
  warn "Health check timed out; run './scripts/voxflow.sh logs' to inspect logs."
  return 1
}

extract_reclaimed() {
  awk '
    /Total reclaimed space:/ { line = $0 }
    /^Total:[[:space:]]+/    { sub(/^Total:[[:space:]]+/, "Total reclaimed space: "); line = $0 }
    END { print (line != "" ? line : "Total reclaimed space: 0B") }
  '
}

prune_project_containers() {
  local stopped
  stopped="$(docker ps -aq --filter "label=com.docker.compose.project=${COMPOSE_PROJECT}" --filter "status=exited" --filter "status=dead" 2>/dev/null || true)"
  if [[ -z "$stopped" ]]; then
    log "Stopped project containers: none to clean"
    return 0
  fi
  local out
  if out="$(docker container prune -f --filter "label=com.docker.compose.project=${COMPOSE_PROJECT}" 2>&1)"; then
    log "Stopped project containers: $(printf '%s\n' "$out" | extract_reclaimed)"
  else
    warn "Failed to prune stopped project containers: ${out}"
  fi
}

prune_dangling_images() {
  local dangling
  dangling="$(docker images -qf "dangling=true" 2>/dev/null || true)"
  if [[ -z "$dangling" ]]; then
    log "Dangling images: none to clean"
    return 0
  fi
  local out
  if out="$(docker image prune -f 2>&1)"; then
    log "Dangling images: $(printf '%s\n' "$out" | extract_reclaimed)"
  else
    warn "Failed to prune dangling images: ${out}"
  fi
}

get_reclaimable_build_cache() {
  docker system df --format '{{.Type}}\t{{.Reclaimable}}' 2>/dev/null | \
    awk -F'\t' '$1 == "Build Cache" { print $2; exit }'
}

has_reclaimable_build_cache() {
  local reclaimable
  reclaimable="$(get_reclaimable_build_cache)"
  [[ -n "$reclaimable" && "$reclaimable" != "0B" && "$reclaimable" != "0B (0%)" ]]
}

prune_build_cache() {
  local mode="${1:-expired}"
  local ttl="${VOXFLOW_BUILD_CACHE_TTL:-72h}"
  local max_space="${VOXFLOW_BUILD_CACHE_MAX_SPACE:-2GB}"
  local out

  if ! has_reclaimable_build_cache; then
    log "Build cache: none reclaimable"
    return 0
  fi

  case "$mode" in
    all)
      if out="$(docker builder prune -af 2>&1)"; then
        log "Build cache (all unused): $(printf '%s\n' "$out" | extract_reclaimed)"
      else
        warn "Failed to prune build cache: ${out}"
      fi
      ;;
    cap)
      if out="$(docker builder prune -f --max-used-space "${max_space}" 2>&1)"; then
        log "Build cache (cap <= ${max_space}): $(printf '%s\n' "$out" | extract_reclaimed)"
      else
        warn "Skipped capped build cache prune: ${out}"
      fi
      ;;
    *)
      if out="$(docker builder prune -f --filter "until=${ttl}" 2>&1)"; then
        log "Expired build cache (>${ttl}): $(printf '%s\n' "$out" | extract_reclaimed)"
      else
        warn "Skipped expired build cache prune: ${out}"
      fi
      if has_reclaimable_build_cache; then
        if out="$(docker builder prune -f --max-used-space "${max_space}" 2>&1)"; then
          log "Build cache (cap <= ${max_space}): $(printf '%s\n' "$out" | extract_reclaimed)"
        else
          warn "Skipped capped build cache prune: ${out}"
        fi
      fi
      ;;
  esac
}

prune_project_networks() {
  local out
  if out="$(docker network prune -f --filter "label=com.docker.compose.project=${COMPOSE_PROJECT}" 2>&1)"; then
    local removed
    removed="$(printf '%s\n' "$out" | awk 'NR > 1 && NF > 0' | wc -l | tr -d ' ')"
    log "Unused project networks removed: ${removed}"
  else
    warn "Failed to prune unused project networks: ${out}"
  fi
}

# Clean up safe, unused Docker artifacts at lifecycle boundaries.
# Modes:
#   light   - stopped project containers + dangling (<none>) images + build cache cap
#   expired - light + expired build cache older than VOXFLOW_BUILD_CACHE_TTL (default 72h)
#   all     - light + all unused build cache + unused project networks
prune_docker_artifacts() {
  local reason="${1:-manual}"
  local mode="${2:-expired}"
  log "Checking unused Docker artifacts (${reason}) ..."
  prune_project_containers
  prune_dangling_images
  case "$mode" in
    light)   prune_build_cache "cap" ;;
    expired) prune_build_cache "expired" ;;
    all)
      prune_build_cache "all"
      prune_project_networks
      ;;
    *) warn "Unknown prune mode: ${mode}" ;;
  esac
}

cmd_build() {
  require_docker_daemon
  load_env
  local args=()
  local auto_prune="${VOXFLOW_AUTO_PRUNE:-1}"
  export VOXFLOW_INSTALL_ONNX="${VOXFLOW_INSTALL_ONNX:-1}"
  export VOXFLOW_ENABLE_SILERO_ONNX="${VOXFLOW_ENABLE_SILERO_ONNX:-1}"
  for arg in "$@"; do
    case "$arg" in
      --no-cache)  args+=(--no-cache) ;;
      --onnx)      export VOXFLOW_INSTALL_ONNX=1 ;;
      --silero)    export VOXFLOW_ENABLE_SILERO_ONNX=1 ;;
      --no-onnx)   export VOXFLOW_INSTALL_ONNX=0 ;;
      --no-silero) export VOXFLOW_ENABLE_SILERO_ONNX=0 ;;
      --no-models) export VOXFLOW_INSTALL_ONNX=0; export VOXFLOW_ENABLE_SILERO_ONNX=0 ;;
      --no-prune)  auto_prune=0 ;;
      *)           die "Unknown option: $arg" ;;
    esac
  done
  mkdir -p "${ROOT_DIR}/models" "${ROOT_DIR}/out"
  log "Building Docker images (VOXFLOW_INSTALL_ONNX=${VOXFLOW_INSTALL_ONNX}, VOXFLOW_ENABLE_SILERO_ONNX=${VOXFLOW_ENABLE_SILERO_ONNX}) ..."
  "${COMPOSE_CMD[@]}" build ${args[@]+"${args[@]}"}
  log "Docker image build complete."
  if [[ "$auto_prune" == "1" ]]; then
    prune_docker_artifacts "post-build" "expired"
  fi
}

cmd_start() {
  require_docker_daemon
  load_env
  mkdir -p "${ROOT_DIR}/models" "${ROOT_DIR}/out"
  log "Starting container stack ..."
  "${COMPOSE_CMD[@]}" up -d --remove-orphans
  wait_http_health || true
  "${COMPOSE_CMD[@]}" ps
}

cmd_stop() {
  require_docker_daemon
  load_env
  local auto_prune="${VOXFLOW_AUTO_PRUNE:-1}"
  for arg in "$@"; do
    case "$arg" in
      --no-prune) auto_prune=0 ;;
      *)          die "Unknown option: $arg" ;;
    esac
  done
  log "Stopping container stack ..."
  "${COMPOSE_CMD[@]}" down --remove-orphans
  log "Containers stopped."
  if [[ "$auto_prune" == "1" ]]; then
    prune_docker_artifacts "post-stop" "light"
  fi
}

cmd_restart() {
  require_docker_daemon
  load_env
  local auto_prune="${VOXFLOW_AUTO_PRUNE:-1}"
  for arg in "$@"; do
    case "$arg" in
      --no-prune) auto_prune=0 ;;
      *)          die "Unknown option: $arg" ;;
    esac
  done
  log "Restarting container stack (applying latest .env) ..."
  "${COMPOSE_CMD[@]}" up -d --force-recreate --remove-orphans
  if wait_http_health; then
    if [[ "$auto_prune" == "1" ]]; then
      prune_docker_artifacts "post-restart" "light"
    fi
  else
    warn "Skipping automatic Docker cleanup because health check did not pass."
  fi
  "${COMPOSE_CMD[@]}" ps
}

cmd_rebuild() {
  require_docker_daemon
  load_env
  local build_args=()
  local auto_prune="${VOXFLOW_AUTO_PRUNE:-1}"
  export VOXFLOW_INSTALL_ONNX="${VOXFLOW_INSTALL_ONNX:-1}"
  export VOXFLOW_ENABLE_SILERO_ONNX="${VOXFLOW_ENABLE_SILERO_ONNX:-1}"
  for arg in "$@"; do
    case "$arg" in
      --no-cache)  build_args+=(--no-cache) ;;
      --onnx)      export VOXFLOW_INSTALL_ONNX=1 ;;
      --silero)    export VOXFLOW_ENABLE_SILERO_ONNX=1 ;;
      --no-onnx)   export VOXFLOW_INSTALL_ONNX=0 ;;
      --no-silero) export VOXFLOW_ENABLE_SILERO_ONNX=0 ;;
      --no-models) export VOXFLOW_INSTALL_ONNX=0; export VOXFLOW_ENABLE_SILERO_ONNX=0 ;;
      --no-prune)  auto_prune=0 ;;
      *)           die "Unknown option: $arg" ;;
    esac
  done
  mkdir -p "${ROOT_DIR}/models" "${ROOT_DIR}/out"
  log "Rebuilding and starting container stack (VOXFLOW_INSTALL_ONNX=${VOXFLOW_INSTALL_ONNX}, VOXFLOW_ENABLE_SILERO_ONNX=${VOXFLOW_ENABLE_SILERO_ONNX}) ..."
  if ((${#build_args[@]} > 0)); then
    "${COMPOSE_CMD[@]}" build "${build_args[@]}"
    "${COMPOSE_CMD[@]}" up -d --force-recreate --remove-orphans
  else
    "${COMPOSE_CMD[@]}" up -d --build --force-recreate --remove-orphans
  fi
  if wait_http_health; then
    if [[ "$auto_prune" == "1" ]]; then
      prune_docker_artifacts "post-rebuild" "expired"
    fi
  else
    warn "Skipping automatic Docker cleanup because health check did not pass."
  fi
  "${COMPOSE_CMD[@]}" ps
}

cmd_prune() {
  require_docker_daemon
  load_env
  local mode="expired"
  for arg in "$@"; do
    case "$arg" in
      --all) mode="all" ;;
      *)     die "Unknown option: $arg" ;;
    esac
  done
  prune_docker_artifacts "manual" "$mode"
  log "Current Docker disk usage:"
  docker system df
}

cmd_status() {
  require_docker_daemon
  "${COMPOSE_CMD[@]}" ps
}

cmd_logs() {
  require_docker_daemon
  "${COMPOSE_CMD[@]}" logs -f --tail=100 "$@"
}

cmd_baseline() {
  if command -v go >/dev/null 2>&1; then
    log "Running locked fixed-500 baseline replay locally ..."
    make baseline
  else
    require_docker_daemon
    log "Running locked fixed-500 baseline replay inside container ..."
    "${COMPOSE_CMD[@]}" run --rm --entrypoint /bin/sh voxflow-server -c \
      "voxflow-synthpause -out /app/out/pause-set -n 300 -seed 1 && \
       voxflow-replay -dataset /app/out/pause-set/manifest.json -out /app/out/baseline-fixed500 -arm fixed -fixed-ms 500"
  fi
}

# ---- Local development mode (no Docker) -------------------------------------

is_pid_running() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null
}

split_bc_enabled() {
  [[ ",${COMPOSE_PROFILES:-}," == *",split-bc,"* || "${INFER_ROLE:-}" == "eou" ]]
}

cmd_local_start() {
  load_env
  mkdir -p "$RUN_DIR"
  if split_bc_enabled; then
    if ! is_pid_running "$WORKER_PID_FILE"; then
      log "Starting EOU inference-worker locally (${LOCAL_SOCK}) ..."
      INFER_ROLE=eou INFER_SOCKET="$LOCAL_SOCK" \
        nohup python3 "${ROOT_DIR}/inference-worker/server.py" \
        >"${RUN_DIR}/infer-worker.log" 2>&1 &
      echo $! >"$WORKER_PID_FILE"
      sleep 1
    else
      log "inference-worker (eou) is already running (PID $(cat "$WORKER_PID_FILE"))"
    fi

    if ! is_pid_running "$BC_WORKER_PID_FILE"; then
      log "Starting BC inference-worker locally (${LOCAL_BC_SOCK}) ..."
      INFER_ROLE=bc INFER_SOCKET="$LOCAL_BC_SOCK" \
        nohup python3 "${ROOT_DIR}/inference-worker/server.py" \
        >"${RUN_DIR}/infer-worker-bc.log" 2>&1 &
      echo $! >"$BC_WORKER_PID_FILE"
      sleep 1
    else
      log "inference-worker (bc) is already running (PID $(cat "$BC_WORKER_PID_FILE"))"
    fi
  else
    if is_pid_running "$BC_WORKER_PID_FILE"; then
      kill "$(cat "$BC_WORKER_PID_FILE")" 2>/dev/null || true
    fi
    rm -f "$BC_WORKER_PID_FILE" "$LOCAL_BC_SOCK"
    if ! is_pid_running "$WORKER_PID_FILE"; then
      log "Starting combined inference-worker locally (${LOCAL_SOCK}) ..."
      INFER_ROLE=all INFER_SOCKET="$LOCAL_SOCK" \
        nohup python3 "${ROOT_DIR}/inference-worker/server.py" \
        >"${RUN_DIR}/infer-worker.log" 2>&1 &
      echo $! >"$WORKER_PID_FILE"
      sleep 1
    else
      log "inference-worker (all) is already running (PID $(cat "$WORKER_PID_FILE"))"
    fi
  fi

  if ! is_pid_running "$SERVER_PID_FILE"; then
    local bin="${RUN_DIR}/voxflow-server"
    log "Building and starting voxflow-server locally ..."
    go build -o "$bin" ./cmd/server
    if split_bc_enabled; then
      VOXFLOW_INFER_SOCKET="$LOCAL_SOCK" VOXFLOW_INFER_BC_SOCKET="$LOCAL_BC_SOCK" \
        nohup "$bin" \
        >"${RUN_DIR}/voxflow-server.log" 2>&1 &
    else
      VOXFLOW_INFER_SOCKET="$LOCAL_SOCK" \
        nohup "$bin" \
        >"${RUN_DIR}/voxflow-server.log" 2>&1 &
    fi
    echo $! >"$SERVER_PID_FILE"
    wait_http_health || true
  else
    log "voxflow-server is already running (PID $(cat "$SERVER_PID_FILE"))"
  fi
}

cmd_local_stop() {
  for pf in "$SERVER_PID_FILE" "$BC_WORKER_PID_FILE" "$WORKER_PID_FILE"; do
    if is_pid_running "$pf"; then
      local pid
      pid="$(cat "$pf")"
      log "Stopping PID ${pid} ($(basename "$pf")) ..."
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  done
  rm -f "$LOCAL_SOCK" "$LOCAL_BC_SOCK"
  log "Local processes stopped."
}

cmd_local_status() {
  for name_pf in "inference-worker(eou):${WORKER_PID_FILE}" "inference-worker(bc):${BC_WORKER_PID_FILE}" "voxflow-server:${SERVER_PID_FILE}"; do
    local name="${name_pf%%:*}"
    local pf="${name_pf#*:}"
    if is_pid_running "$pf"; then
      log "${name}: RUNNING (PID $(cat "$pf"))"
    else
      log "${name}: STOPPED"
    fi
  done
}

usage() {
  cat <<'EOF'
Usage: ./scripts/voxflow.sh <command> [options]

Docker lifecycle:
  build [--no-cache] [--no-onnx] [--no-silero] [--no-models] [--no-prune]
                                                         Build images (ONNX + Silero enabled by default) and prune cache
  start                                                  Start container stack in background and wait for health
  stop [--no-prune]                                      Stop and remove container stack, prune dangling images
  restart [--no-prune]                                   Restart container stack and prune dangling images
  rebuild [--no-cache] [--no-onnx] [--no-silero] [--no-models] [--no-prune]
                                                         Rebuild (ONNX + Silero enabled by default), recreate, and prune
  prune [--all]                                          Clean stopped project containers, dangling images, and build cache
  status                                                 Show container status
  logs [service]                                         Follow logs (voxflow-server | inference-worker)

Evaluation & local development:
  baseline                      Generate synthetic pause set and run locked fixed-500 baseline
  local-start                   Start Python worker + Go server directly on host
  local-stop                    Stop local worker + server processes
  local-status                  Show local process status

Environment variables:
  VOXFLOW_AUTO_PRUNE=1             Set to 0 to disable automatic cleanup on build/rebuild/restart/stop
  VOXFLOW_BUILD_CACHE_TTL=72h      Expiration window for automatic build cache pruning (default: 72h)
  VOXFLOW_BUILD_CACHE_MAX_SPACE=2GB Max retained build cache size during automatic pruning (default: 2GB)
EOF
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  build)        cmd_build "$@" ;;
  start)        cmd_start "$@" ;;
  stop)         cmd_stop "$@" ;;
  restart)      cmd_restart "$@" ;;
  rebuild)      cmd_rebuild "$@" ;;
  prune)        cmd_prune "$@" ;;
  status)       cmd_status "$@" ;;
  logs)         cmd_logs "$@" ;;
  baseline)     cmd_baseline "$@" ;;
  local-start)  cmd_local_start "$@" ;;
  local-stop)   cmd_local_stop "$@" ;;
  local-status) cmd_local_status "$@" ;;
  help|-h|--help) usage ;;
  *) die "Unknown command: $cmd (run './scripts/voxflow.sh help' for usage)" ;;
esac

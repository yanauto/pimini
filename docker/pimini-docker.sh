#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${PIMINI_DOCKER_IMAGE:-pimini-sandbox:latest}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

usage() {
  cat <<'EOF'
Usage: pimini-docker.sh [--build] <workspace_dir> <staging_dir> [-- command...]

Hardened optional Docker sandbox wrapper for PiMini:
  - Enforces --network=none, --read-only, --cap-drop=ALL, no-new-privileges
  - Mounts <workspace_dir> READ-ONLY (/workspace:ro)
  - Mounts <staging_dir> READ-WRITE (/staging:rw)
  - Refuses broad host directories (/, /Users, $HOME, Desktop, Documents, workspace)
EOF
}

if [[ $# -eq 0 ]]; then
  usage
  exit 2
fi

if [[ "$1" == "--help" || "$1" == "-h" ]]; then
  usage
  exit 0
fi

if [[ "$1" == "--build" ]]; then
  docker build -f "${REPO_ROOT}/docker/Dockerfile" -t "$IMAGE_NAME" "$REPO_ROOT"
  exit 0
fi

if [[ $# -lt 2 ]]; then
  usage >&2
  exit 2
fi

WS_RAW="$1"
ST_RAW="$2"
shift 2

CMD_ARGS=()
if [[ $# -gt 0 && "$1" == "--" ]]; then
  shift
  CMD_ARGS=("$@")
fi

WS_ABS="$(cd "$WS_RAW" && pwd -P)"
mkdir -p "$ST_RAW"
ST_ABS="$(cd "$ST_RAW" && pwd -P)"
HOME_ABS="$(cd "$HOME" && pwd -P)"

check_mount() {
  local target="$1"
  case "$target" in
    "/"|"/Users"|"/home"|"/etc"|"/private/etc"|"/System"|"$HOME_ABS"|"$HOME_ABS/Desktop"|"$HOME_ABS/Documents"|"$HOME_ABS/workspace")
      echo "[pimini-docker] Refusing broad or sensitive mount: $target" >&2
      exit 1
      ;;
  esac
}

check_mount "$WS_ABS"
check_mount "$ST_ABS"

DOCKER_ARGS=(
  run --rm
  --cap-drop=ALL
  --security-opt=no-new-privileges:true
  --network=none
  --read-only
  --tmpfs /tmp:rw,noexec,nosuid
  --pids-limit=256
  --memory=4g
  --cpus=4
  -e "TZ=Asia/Shanghai"
  -e "HOME=/staging"
  -v "${WS_ABS}:/workspace:ro"
  -v "${ST_ABS}:/staging:rw"
  -w /workspace
)

if [[ ${#CMD_ARGS[@]} -gt 0 ]]; then
  DOCKER_ARGS+=(--entrypoint /bin/sh "$IMAGE_NAME" -c "${CMD_ARGS[*]}")
else
  DOCKER_ARGS+=("$IMAGE_NAME" doctor)
fi

exec docker "${DOCKER_ARGS[@]}"

#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
STATE_DIR="${PIMINI_STATE_DIR:-${REPO_ROOT}/.pimini}"
WORKSPACE_DIR="${1:-${REPO_ROOT}/runs/demo_workspace}"

mkdir -p "$WORKSPACE_DIR"
if [[ ! -f "${WORKSPACE_DIR}/welcome.md" ]]; then
  cat > "${WORKSPACE_DIR}/welcome.md" <<'EOF'
# PiMini Demo Workspace

Monthly internet bill: $59.00 due on the 15th.
EOF
fi

echo "[pimini] Installing editable package (pure Python 3.12+ stdlib, zero runtime deps)..."
python3 -m pip install --no-deps --no-build-isolation -e "$REPO_ROOT" >/dev/null 2>&1 || true

echo "[pimini] Running environment doctor..."
PYTHONPATH="$REPO_ROOT" python3 -m pimini --state-dir "$STATE_DIR" doctor

echo "[pimini] Initializing state directory at ${STATE_DIR}..."
PYTHONPATH="$REPO_ROOT" python3 -m pimini --state-dir "$STATE_DIR" init --workspace "$WORKSPACE_DIR"

echo
echo "Next steps:"
echo "  1. Start Tier -1 daemon (auto-spawns and idle-reaps llama-server):"
echo "     python3 -m pimini --state-dir \"$STATE_DIR\" daemon --workspace \"$WORKSPACE_DIR\" --model-path /path/to/model.gguf --idle-ttl 120"
echo "  2. Run a sandboxed query against an existing local llama-server:"
echo "     python3 -m pimini --state-dir \"$STATE_DIR\" ask \"What is the monthly internet bill?\" --workspace \"$WORKSPACE_DIR\" --base-url http://127.0.0.1:18088"
echo "  3. Review and approve any staged edits or gated actions:"
echo "     python3 -m pimini --state-dir \"$STATE_DIR\" approvals"

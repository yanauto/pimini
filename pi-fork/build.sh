#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
UPSTREAM_REPO="https://github.com/earendil-works/pi.git"
UPSTREAM_COMMIT="0cee95fcf33fa33e59f953e04e23d61ae31ce455"
CHECKOUT_DIR="${PIMINI_PI_CHECKOUT:-${REPO_ROOT}/runs/pi-upstream}"
PATCH_DIR="${REPO_ROOT}/pi-fork/patches"

mkdir -p "$(dirname "$CHECKOUT_DIR")"

if [[ ! -d "${CHECKOUT_DIR}/.git" ]]; then
  echo "[pi-fork] Cloning MIT upstream earendil-works/pi into ${CHECKOUT_DIR}..."
  git clone --depth 1 "$UPSTREAM_REPO" "$CHECKOUT_DIR"
fi

cd "$CHECKOUT_DIR"
CUR_SHA="$(git rev-parse HEAD)"
if [[ "$CUR_SHA" != "$UPSTREAM_COMMIT" ]]; then
  git fetch --depth 1 origin "$UPSTREAM_COMMIT"
  git checkout -f "$UPSTREAM_COMMIT"
fi

git checkout -- .
for patch_file in "${PATCH_DIR}"/*.patch; do
  [[ -f "$patch_file" ]] || continue
  echo "[pi-fork] Applying patch: $(basename "$patch_file")"
  git apply --check "$patch_file"
  git apply "$patch_file"
done

# Unset proxy CA env overrides that can break npm TLS on local proxy setups.
echo "[pi-fork] Installing dependencies and building isolated pi 1.8.0..."
env -u npm_config_cafile -u NODE_EXTRA_CA_CERTS -u SSL_CERT_FILE -u REQUESTS_CA_BUNDLE -u CURL_CA_BUNDLE \
  npm ci --no-audit --no-fund
env -u npm_config_cafile -u NODE_EXTRA_CA_CERTS -u SSL_CERT_FILE -u REQUESTS_CA_BUNDLE -u CURL_CA_BUNDLE \
  npm run hydrate:model-data
npm run build:offline

PI_CLI="${CHECKOUT_DIR}/packages/coding-agent/dist/cli.js"
echo "[pi-fork] Built isolated pi CLI: ${PI_CLI} (version $(node "$PI_CLI" --version))"

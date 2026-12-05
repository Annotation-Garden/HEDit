#!/bin/bash
# auto-update-dev.sh - Minimal auto-update for dev channel
# Cron: */15 * * * * /path/to/deploy/auto-update-dev.sh >> /var/log/hedit/auto-update-dev.log 2>&1

REGISTRY_IMAGE="ghcr.io/annotation-garden/hedit:dev"
CONTAINER_NAME="hedit-dev"
HOST_PORT=38428
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCK_FILE="/tmp/hedit-dev-update.lock"

# Prevent concurrent runs
[ -f "$LOCK_FILE" ] && exit 0
echo $$ > "$LOCK_FILE"
trap "rm -f $LOCK_FILE" EXIT

# Get current container image ID
RUNNING_ID=$(docker inspect "$CONTAINER_NAME" --format='{{.Image}}' 2>/dev/null)

# Pull latest
docker pull "$REGISTRY_IMAGE" > /dev/null 2>&1 || { rm -f "$LOCK_FILE"; exit 1; }

# Get new image ID
NEW_ID=$(docker inspect "$REGISTRY_IMAGE" --format='{{.Id}}' 2>/dev/null)

# Compare and update if different
if [ "$RUNNING_ID" != "$NEW_ID" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M')] Updating dev container..."

    # Render .env from Infisical; on failure the existing .env is kept
    bash "${SCRIPT_DIR}/sync-env.sh" || echo "[$(date '+%Y-%m-%d %H:%M')] WARNING: Infisical sync failed; deploying with the existing .env"

    # Refuse before the running container is stopped, not after
    ENV_FILE="${SCRIPT_DIR}/../.env"
    if [ ! -f "$ENV_FILE" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M')] ERROR: No .env file at ${ENV_FILE}. Refusing to replace the container with one that has no configuration."
        exit 1
    fi
    ENV_ARGS="--env-file $ENV_FILE"

    docker stop "$CONTAINER_NAME" 2>/dev/null || true
    docker rm "$CONTAINER_NAME" 2>/dev/null || true

    # Create persistent feedback directory
    FEEDBACK_DIR="/var/lib/hedit/${CONTAINER_NAME}/feedback"
    mkdir -p "${FEEDBACK_DIR}/unprocessed" "${FEEDBACK_DIR}/processed" 2>/dev/null || true

    # Create persistent telemetry directory
    TELEMETRY_DIR="/var/lib/hedit/${CONTAINER_NAME}/telemetry"
    mkdir -p "${TELEMETRY_DIR}" 2>/dev/null || true

    docker run -d \
        --name "$CONTAINER_NAME" \
        --restart unless-stopped \
        -p "127.0.0.1:${HOST_PORT}:38427" \
        -v "${FEEDBACK_DIR}:/app/feedback" \
        -v "${TELEMETRY_DIR}:/app/telemetry" \
        $ENV_ARGS \
        "$REGISTRY_IMAGE" > /dev/null

    # On hedtools the hed-lsp daemon runs on the Docker network "hed-lsp";
    # joining it lets HED_LSP_URL=http://hed-lsp:38530 resolve.
    if docker network inspect hed-lsp > /dev/null 2>&1; then
        docker network connect hed-lsp "$CONTAINER_NAME" || \
            echo "[$(date '+%Y-%m-%d %H:%M')] WARNING: Could not attach $CONTAINER_NAME to the hed-lsp network"
    else
        echo "[$(date '+%Y-%m-%d %H:%M')] Docker network hed-lsp not found; $CONTAINER_NAME uses HED_LSP_URL as configured"
    fi

    echo "[$(date '+%Y-%m-%d %H:%M')] Dev updated: ${NEW_ID:7:12}"
fi

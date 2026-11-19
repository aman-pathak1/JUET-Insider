
#!/bin/bash
set -Eeuo pipefail

APP_DIR="/home/ec2-user/JUET_College_Chatbot"
DATA_DIR="/home/ec2-user/juet-persistent-data"
BACKUP_DIR="/home/ec2-user/juet-production-backup"
STAGING_DIR="/home/ec2-user/juet-deploy-staging"
ENV_FILE="$APP_DIR/.env"
NETWORK="juet-network"
SHA="${1:-latest}"

cd "$GITHUB_WORKSPACE"

echo "Building backend and frontend..."
docker build -t "juet-backend:$SHA" -f Dockerfile .
docker build -t "juet-frontend:$SHA" \
  --build-arg VITE_API_URL= \
  -f Dockerfile.frontend .

test -f "$ENV_FILE"
test -d "$DATA_DIR"
docker network inspect "$NETWORK" >/dev/null

# Keep a rollback copy of the currently running containers.
docker rm -f backend-previous frontend-previous >/dev/null 2>&1 || true

OLD_BACKEND=0
OLD_FRONTEND=0
NEW_BACKEND=0
NEW_FRONTEND=0

rollback() {
  echo "Deployment failed. Rolling back..."
  if [ "$NEW_FRONTEND" = "1" ]; then
    docker rm -f frontend >/dev/null 2>&1 || true
  fi
  if [ "$NEW_BACKEND" = "1" ]; then
    docker rm -f backend >/dev/null 2>&1 || true
  fi
  if [ "$OLD_BACKEND" = "1" ]; then
    docker rename backend-previous backend
    docker start backend
  fi
  if [ "$OLD_FRONTEND" = "1" ]; then
    docker rename frontend-previous frontend
    docker start frontend
  fi
}
trap rollback ERR

# Stop backend before syncing its live data, avoiding concurrent SQLite writes.
if docker inspect backend >/dev/null 2>&1; then
  docker stop backend
  docker rename backend backend-previous
  OLD_BACKEND=1
fi

# Refresh persistent data from the stopped production container.
if [ "$OLD_BACKEND" = "1" ]; then
  mkdir -p "$STAGING_DIR"
  docker cp backend-previous:/app/data/. "$STAGING_DIR/"
  cp -a "$STAGING_DIR/." "$DATA_DIR/"
  rm -rf "$STAGING_DIR"
fi

# Start the new backend with persistent production data.
docker run -d \
  --name backend \
  --restart unless-stopped \
  --network "$NETWORK" \
  --env-file "$ENV_FILE" \
  -e PORT=8000 \
  -v "$DATA_DIR:/app/data" \
  --health-cmd='python -c "import urllib.request; urllib.request.urlopen(\"http://localhost:8000/health\", timeout=5)"' \
  --health-interval=15s \
  --health-timeout=10s \
  --health-retries=5 \
  --health-start-period=60s \
  "juet-backend:$SHA"
NEW_BACKEND=1

echo "Waiting for backend health..."
for i in $(seq 1 60); do
  STATUS=$(docker inspect --format='{{.State.Health.Status}}' backend 2>/dev/null || true)
  if [ "$STATUS" = "healthy" ]; then
    break
  fi
  if [ "$STATUS" = "unhealthy" ]; then
    echo "Backend health check failed"
    false
  fi
  sleep 5
done
[ "$(docker inspect --format='{{.State.Health.Status}}' backend)" = "healthy" ]

# Replace frontend only after backend is healthy.
if docker inspect frontend >/dev/null 2>&1; then
  docker stop frontend
  docker rename frontend frontend-previous
  OLD_FRONTEND=1
fi

docker run -d \
  --name frontend \
  --restart unless-stopped \
  --network "$NETWORK" \
  "juet-frontend:$SHA"
NEW_FRONTEND=1

echo "Waiting for frontend..."
for i in $(seq 1 30); do
  if docker exec frontend wget -q -O- http://localhost:8080/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
docker exec frontend wget -q -O- http://localhost:8080/health >/dev/null

# Deployment succeeded; remove rollback containers.
docker rm -f backend-previous frontend-previous >/dev/null 2>&1 || true
trap - ERR

echo "Deployment successful: $SHA"

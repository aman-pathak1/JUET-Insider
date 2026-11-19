#!/bin/bash
# =============================================================
# JUET College Chatbot - Manual Google Cloud Deployment Script
#
# Usage:
#   chmod +x deploy.sh
#   ./deploy.sh
#
# Prerequisites:
#   1. Install Google Cloud CLI: https://cloud.google.com/sdk/docs/install
#   2. Run: gcloud auth login
#   3. Run: gcloud auth configure-docker asia-south1-docker.pkg.dev
# =============================================================

set -e  # Exit on any error

# ---- CONFIGURE THESE ----
PROJECT_ID="your-gcp-project-id"          # <-- Apna GCP Project ID daalo
REGION="asia-south1"                        # Mumbai (India ke liye sabse close)
BACKEND_SERVICE="juet-chatbot-api"
FRONTEND_SERVICE="juet-chatbot-ui"
REPO_NAME="juet-chatbot"
# -------------------------

REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}"

echo "============================================="
echo " JUET Chatbot - Google Cloud Deployment"
echo "============================================="
echo "Project: $PROJECT_ID"
echo "Region:  $REGION"
echo ""

# Step 1: Set active project
echo "[1/8] Setting GCP project..."
gcloud config set project $PROJECT_ID

# Step 2: Enable required APIs
echo "[2/8] Enabling required Google Cloud APIs..."
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  secretmanager.googleapis.com \
  --quiet

# Step 3: Create Artifact Registry repository (if not exists)
echo "[3/8] Creating Artifact Registry repository..."
gcloud artifacts repositories create $REPO_NAME \
  --repository-format=docker \
  --location=$REGION \
  --description="JUET Chatbot Docker images" \
  --quiet 2>/dev/null || echo "  (Repository already exists, skipping)"

# Step 4: Store secrets in Secret Manager
echo "[4/8] Storing API keys in Secret Manager..."
echo "  Creating GROQ_API_KEY secret..."
echo -n "$GROQ_API_KEY" | gcloud secrets create GROQ_API_KEY --data-file=- --quiet 2>/dev/null || \
  echo -n "$GROQ_API_KEY" | gcloud secrets versions add GROQ_API_KEY --data-file=- --quiet

echo "  Creating HF_TOKEN secret..."
echo -n "$HF_TOKEN" | gcloud secrets create HF_TOKEN --data-file=- --quiet 2>/dev/null || \
  echo -n "$HF_TOKEN" | gcloud secrets versions add HF_TOKEN --data-file=- --quiet

echo "  Creating LANGSMITH_API_KEY secret..."
echo -n "$LANGSMITH_API_KEY" | gcloud secrets create LANGSMITH_API_KEY --data-file=- --quiet 2>/dev/null || \
  echo -n "$LANGSMITH_API_KEY" | gcloud secrets versions add LANGSMITH_API_KEY --data-file=- --quiet

# Step 5: Build and push Backend image
echo "[5/8] Building and pushing Backend image..."
docker build -f Dockerfile -t ${REGISTRY}/${BACKEND_SERVICE}:latest .
docker push ${REGISTRY}/${BACKEND_SERVICE}:latest

# Step 6: Deploy Backend to Cloud Run
echo "[6/8] Deploying Backend to Cloud Run..."
gcloud run deploy $BACKEND_SERVICE \
  --image=${REGISTRY}/${BACKEND_SERVICE}:latest \
  --region=$REGION \
  --platform=managed \
  --allow-unauthenticated \
  --memory=4Gi \
  --cpu=2 \
  --timeout=300 \
  --concurrency=10 \
  --min-instances=0 \
  --max-instances=3 \
  --set-env-vars="LANGSMITH_TRACING=false,LANGSMITH_PROJECT=juet-chatbot" \
  --set-secrets="GROQ_API_KEY=GROQ_API_KEY:latest,HF_TOKEN=HF_TOKEN:latest,LANGSMITH_API_KEY=LANGSMITH_API_KEY:latest" \
  --quiet

# Get Backend URL
BACKEND_URL=$(gcloud run services describe $BACKEND_SERVICE --region=$REGION --format="value(status.url)")
echo "  Backend deployed at: $BACKEND_URL"

# Step 7: Build and push Frontend image
echo "[7/8] Building and pushing Frontend image..."
docker build -f Dockerfile.frontend -t ${REGISTRY}/${FRONTEND_SERVICE}:latest .
docker push ${REGISTRY}/${FRONTEND_SERVICE}:latest

# Step 8: Deploy Frontend to Cloud Run
echo "[8/8] Deploying Frontend to Cloud Run..."
gcloud run deploy $FRONTEND_SERVICE \
  --image=${REGISTRY}/${FRONTEND_SERVICE}:latest \
  --region=$REGION \
  --platform=managed \
  --allow-unauthenticated \
  --memory=512Mi \
  --cpu=1 \
  --timeout=120 \
  --concurrency=20 \
  --min-instances=0 \
  --max-instances=5 \
  --set-env-vars="BACKEND_API_URL=${BACKEND_URL}" \
  --quiet

# Get Frontend URL
FRONTEND_URL=$(gcloud run services describe $FRONTEND_SERVICE --region=$REGION --format="value(status.url)")

# Update Backend CORS with Frontend URL
echo "  Updating Backend CORS with Frontend URL..."
gcloud run services update $BACKEND_SERVICE \
  --region=$REGION \
  --set-env-vars="FRONTEND_URL=${FRONTEND_URL},LANGSMITH_TRACING=false,LANGSMITH_PROJECT=juet-chatbot" \
  --quiet

echo ""
echo "============================================="
echo " ✅ Deployment Complete!"
echo "============================================="
echo " Backend API:  $BACKEND_URL"
echo " Frontend UI:  $FRONTEND_URL"
echo " API Docs:     ${BACKEND_URL}/docs"
echo "============================================="

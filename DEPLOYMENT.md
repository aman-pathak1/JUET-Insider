# ☁️ JUET Chatbot — Google Cloud Deployment Guide

## 📋 Prerequisites

1. **Google Cloud Account** — [console.cloud.google.com](https://console.cloud.google.com)
2. **Google Cloud CLI** — [Install gcloud](https://cloud.google.com/sdk/docs/install)
3. **Docker Desktop** — [Install Docker](https://www.docker.com/products/docker-desktop)
4. **API Keys ready:**
   - `GROQ_API_KEY` from [console.groq.com](https://console.groq.com/keys)
   - `HF_TOKEN` from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   - `LANGSMITH_API_KEY` from [smith.langchain.com](https://smith.langchain.com) *(optional)*

---

## 🚀 Deployment Steps (Ek Baar Karo)

### Step 1 — GCloud Setup

```bash
# Login karo
gcloud auth login

# Docker ke liye auth configure karo
gcloud auth configure-docker asia-south1-docker.pkg.dev

# Project set karo (apna project ID daalo)
gcloud config set project YOUR_PROJECT_ID
```

### Step 2 — APIs Enable Karo

```bash
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com
```

### Step 3 — ChromaDB Upload to GCS ⚠️ IMPORTANT

> Ye step ZAROORI hai! Local ChromaDB Cloud Run pe nahi chalega.

```bash
# GCS bucket banao
gsutil mb -l asia-south1 gs://juet-chatbot-data

# ChromaDB upload karo
gsutil -m cp -r data/processed/juet_chroma_db gs://juet-chatbot-data/chroma_db

# Data folder bhi upload karo
gsutil -m cp -r data/processed gs://juet-chatbot-data/processed
```

### Step 4 — API Keys Secret Manager mein daalo

```bash
# Groq key
echo -n "your_actual_groq_key" | gcloud secrets create GROQ_API_KEY --data-file=-

# HuggingFace token
echo -n "your_actual_hf_token" | gcloud secrets create HF_TOKEN --data-file=-

# LangSmith (optional)
echo -n "your_actual_langsmith_key" | gcloud secrets create LANGSMITH_API_KEY --data-file=-
```

### Step 5 — Backend Build & Deploy

```bash
# Backend image build karo
docker build -f Dockerfile -t asia-south1-docker.pkg.dev/YOUR_PROJECT_ID/juet-chatbot/juet-chatbot-api:latest .

# Push karo
docker push asia-south1-docker.pkg.dev/YOUR_PROJECT_ID/juet-chatbot/juet-chatbot-api:latest

# Cloud Run pe deploy karo
gcloud run deploy juet-chatbot-api \
  --image=asia-south1-docker.pkg.dev/YOUR_PROJECT_ID/juet-chatbot/juet-chatbot-api:latest \
  --region=asia-south1 \
  --memory=4Gi \
  --cpu=2 \
  --allow-unauthenticated \
  --set-secrets="GROQ_API_KEY=GROQ_API_KEY:latest,HF_TOKEN=HF_TOKEN:latest"
```

### Step 6 — Frontend Build & Deploy

```bash
# Backend URL note karo (Step 5 ke baad milega)
BACKEND_URL="https://juet-chatbot-api-xxxx-uc.a.run.app"

# Frontend image build karo
docker build -f Dockerfile.frontend -t asia-south1-docker.pkg.dev/YOUR_PROJECT_ID/juet-chatbot/juet-chatbot-ui:latest .

# Push karo
docker push asia-south1-docker.pkg.dev/YOUR_PROJECT_ID/juet-chatbot/juet-chatbot-ui:latest

# Cloud Run pe deploy karo
gcloud run deploy juet-chatbot-ui \
  --image=asia-south1-docker.pkg.dev/YOUR_PROJECT_ID/juet-chatbot/juet-chatbot-ui:latest \
  --region=asia-south1 \
  --memory=512Mi \
  --allow-unauthenticated \
  --set-env-vars="BACKEND_API_URL=${BACKEND_URL}"
```

### Step 7 — CORS Update (Frontend URL se)

```bash
# Frontend URL note karo
FRONTEND_URL="https://juet-chatbot-ui-xxxx-uc.a.run.app"

# Backend mein CORS update karo
gcloud run services update juet-chatbot-api \
  --region=asia-south1 \
  --set-env-vars="FRONTEND_URL=${FRONTEND_URL}"
```

---

## ⚡ Quick Deploy (Sab ek saath)

```bash
# .env file mein saari keys set karo, phir:
source .env
./deploy.sh
```

---

## 💰 Estimated Cost (India region)

| Service | Specification | Approx Cost/Month |
|---------|--------------|-------------------|
| Cloud Run (Backend) | 2 CPU, 4GB RAM, 10 req/s | ₹1,200–₹3,500 |
| Cloud Run (Frontend) | 1 CPU, 512MB, 20 req/s | ₹300–₹800 |
| Artifact Registry | ~2GB images | ₹130 |
| Cloud Storage (GCS) | ~5GB data | ₹85 |
| Secret Manager | 3 secrets | ₹15 |
| **Total** | | **~₹1,730–₹4,530/month** |

> Free tier mein Cloud Run ke 2 million requests free hain per month!

---

## 🐛 Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `ChromaDB not found` | Local path nahi mila | GCS se download karo ya path env var set karo |
| `GROQ_API_KEY not set` | Secret Mount nahi hua | Secret Manager check karo |
| `CORS blocked` | FRONTEND_URL set nahi | Backend mein FRONTEND_URL env var set karo |
| `Container killed (OOM)` | Memory kam | `--memory=4Gi` use karo |
| `Connection refused` | Backend URL galat | BACKEND_API_URL check karo |

---

## 📞 Support

- FastAPI Docs: `https://your-backend-url.run.app/docs`
- Cloud Run Logs: `gcloud run logs read juet-chatbot-api --region=asia-south1`

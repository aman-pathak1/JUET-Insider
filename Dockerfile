# ============================================================
# JUET College Chatbot - Backend API Dockerfile
# Service: FastAPI + LangGraph + ChromaDB + Uvicorn
# Target: Google Cloud Run
# ============================================================

# --- Stage 1: Builder (install dependencies) ---
FROM python:3.11-slim AS builder

# Set working directory
WORKDIR /app

# Install system dependencies needed for building Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# --- Stage 2: Final runtime image ---
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install only runtime system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder stage
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project source code (respects .dockerignore)
COPY . .

# Create data directory for SQLite (will be mounted as volume in production)
RUN mkdir -p /app/data

# Cloud Run injects PORT env variable; default to 8080
ENV PORT=8080

# Non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Expose the port
EXPOSE 8080

# Health check for Cloud Run
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')"

# Start the FastAPI backend
# Uses shell form to expand $PORT environment variable from Cloud Run
CMD uvicorn api.main:app --host 0.0.0.0 --port $PORT --workers 1 --timeout-keep-alive 75

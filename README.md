# JUET Insider — AI-Powered Campus Information Platform

**An intelligent information platform designed to make university information more accessible, searchable, and useful.**

JUET Insider is an AI-powered campus information platform developed for Jaypee University of Engineering and Technology (JUET), Guna. It uses Retrieval-Augmented Generation (RAG) to help students access relevant university information through natural-language queries.

The platform combines document intelligence, hybrid information retrieval, semantic search, and context-aware answer generation to provide reliable responses grounded in university documents.

**Live Platform:** https://3.27.151.12.nip.io

---

## Overview

University information is distributed across academic calendars, placement brochures, faculty directories, notices, and other PDF documents. JUET Insider brings this information together into a centralized conversational platform.

Users can ask questions in natural language and receive contextually relevant answers based on the university's information repository.

The system is designed around three core principles:

- **Information Accessibility:** Make university information easy to discover.
- **Retrieval Accuracy:** Retrieve relevant information from structured and unstructured documents.
- **Grounded Responses:** Generate answers using retrieved university information and provide supporting source references.

## Key Features

### 1. Intelligent RAG-Based Question Answering
- Natural-language interaction with university information.
- Context-aware answer generation using retrieved document content.
- LangGraph-powered workflow orchestration.
- Source-grounded responses with supporting references.
- Contextual retrieval for university-related queries.

### 2. Advanced Document Ingestion
- PDF document extraction and processing.
- Table-aware extraction that preserves table headers and associated records.
- Separate handling of textual content and tabular information.
- Metadata-based document organization.
- Support for academic calendars, placement documents, faculty information, and other university resources.

### 3. Hybrid Information Retrieval
- Semantic search using **BAAI/bge-m3** embeddings.
- ChromaDB for vector-based information storage and retrieval.
- BM25-based keyword retrieval.
- Hybrid retrieval combining semantic and lexical search.
- BGE-based reranking to improve the relevance of retrieved results.
- Metadata-aware retrieval and semester-based filtering.

### 4. Interactive Web Application
- React-based frontend powered by Vite.
- Tailwind CSS for responsive user interface styling.
- FastAPI backend for API communication.
- Streaming chat responses.
- Organized chat interface for interacting with university information.

### 5. Evaluation and Quality Assurance
- Dedicated RAG evaluation pipeline.
- Retrieval and answer-quality testing.
- Evaluation of retrieval relevance and response correctness.
- Automated test suite for ingestion, embeddings, retrieval, and workflow components.
- Validation using a manually prepared set of 50 questions, with 47 correct answers (94% observed accuracy).

### 6. Deployment and Infrastructure
- Docker-based containerization.
- Separate frontend and backend services.
- Caddy reverse proxy with HTTPS.
- Deployment on AWS EC2.
- Production-oriented service configuration.

---

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, Tailwind CSS |
| Backend | FastAPI, Python |
| Workflow Orchestration | LangGraph |
| LLM Integration | Hugging Face Inference Providers, Groq |
| Embedding Model | BAAI/bge-m3 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Reranking | BGE Reranker |
| Document Processing | PyMuPDF, PDF extraction utilities |
| Containerization | Docker |
| Reverse Proxy | Caddy |
| Cloud Infrastructure | AWS EC2 |
| Testing | Pytest |

---

## System Architecture

```text
              USER
                |
                v
       React + Vite Frontend
                |
                v
          FastAPI Backend
                |
                v
        LangGraph Workflow
                |
                v
        Query Processing
                |
                v
       Hybrid Retrieval
          /         \
         v           v
    ChromaDB         BM25
   Vector Search   Keyword Search
         \           /
          v         v
          BGE Reranker
                |
                v
        Relevant Context
                |
                v
         LLM Generation
                |
                v
       Grounded Response
                |
                v
       React Chat Interface
```

## Document Ingestion Pipeline

The ingestion pipeline converts university documents into searchable knowledge.

```text
       University PDF Documents
                  |
                  v
           PDF Extraction
                  |
          +-------+-------+
          |               |
          v               v
     Text Extraction   Table Extraction
          |               |
          v               v
     Text Chunking     Table-Aware
                       Processing
          |               |
          +-------+-------+
                  |
                  v
          Metadata Enrichment
                  |
                  v
             Embeddings
                  |
                  v
              ChromaDB
```

## Project Structure

```text
JUET-Insider/
│
├── agent/
├── api/
├── evaluation/
│   └── relevance/
├── frontend-react/
│   └── src/
│       ├── components/
│       ├── hooks/
│       └── api/
├── frontend/
├── generation/
├── graph/
├── retrieval/
├── scraper/
├── tests/
├── data/
│   ├── raw/
│   └── processed/
│
├── Dockerfile
├── Dockerfile.frontend
├── docker-compose.yml
├── requirements.txt
├── deploy.sh
├── .env.example
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 20+
- npm
- Git
- Hugging Face API token
- Docker (for containerized deployment)

### 1. Clone the Repository

```bash
git clone https://github.com/aman-pathak1/JUET-Insider.git
cd JUET-Insider
```

### 2. Configure Environment Variables

Create a `.env` file using the example configuration:

```bash
cp .env.example .env
```

Add the required API credentials and application configuration to the environment file.

Keep all real credentials private.

### 3. Install Backend Dependencies

```bash
python -m venv .venv
```

Activate the virtual environment.

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 4. Install Frontend Dependencies

```bash
cd frontend-react
npm install
```

### 5. Run the Application

Start the backend from the project root:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Start the frontend in a separate terminal:

```bash
cd frontend-react
npm run dev
```

Open the local frontend URL displayed by Vite in your terminal.

## Docker Deployment

JUET Insider supports containerized deployment using Docker.

Build the backend and frontend images using the project's Docker configuration and deploy the services with the appropriate environment variables and network configuration.

The production deployment uses AWS EC2, Docker containers, and Caddy for HTTPS-enabled access.

## Evaluation

The platform includes a dedicated evaluation setup for assessing retrieval and answer quality.

| Evaluation Metric | Result |
|---|---:|
| Test Questions | 50 |
| Correct Answers | 47 |
| Observed Accuracy | 94% |

The evaluation uses a manually prepared question set covering university-related information. The result represents performance on this test set.

## Project Goals

JUET Insider aims to provide a centralized and intelligent way to access university information. Its architecture brings together document processing, hybrid retrieval, reranking, workflow orchestration, and language-model-based generation in a deployable application.

The platform is designed to make institutional information easier to access while maintaining a strong focus on retrieval relevance and answer grounding.

---

**JUET Insider — Making University Information Intelligent, Searchable, and Accessible.**

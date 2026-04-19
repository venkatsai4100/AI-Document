# AI Document Intelligence System

Flagship NLP project that classifies business documents into multiple labels, compares model performance, and provides feature-level explanations.

## Features

- Multi-label document classification (`/documents/classify`)
- PDF/TXT text extraction (`/documents/extract`)
- Model comparison endpoint (`/models/compare`)
- 5-fold cross-validation metrics (`/evaluation/cross-validate`)
- Explanation endpoint (`/explanations/keywords`) with local keyword attribution
- Polished React UI with three views:
  - Classifier Workspace
  - Model Evaluation
  - Explainability Console

## Stack

- Backend: FastAPI + scikit-learn + pypdf
- Frontend: React + TypeScript + Vite
- Deployment: Docker (backend)

## Run locally

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8001
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Set `VITE_API_BASE_URL=http://localhost:8001` if needed.

## API endpoints

- `GET /health`
- `POST /documents/extract` (form-data file: pdf/txt)
- `POST /documents/classify`
- `POST /evaluation/cross-validate`
- `POST /models/compare`
- `POST /explanations/keywords`

# Specialty Foods Importer — Price & Demand Forecasting (Mini Case Study Code)

This repo contains a **basic, runnable scaffold** for price & demand forecasting tailored to a **specialty foods importer**. 
It includes:
- a simple ML pipeline (XGBoost Regressor),
- tariff-aware features,
- elasticity estimation,
- a FastAPI microservice for "what-if" simulation,
- sample synthetic data so you can run locally without external creds.

> **Impact targets (from case study):** 10% fewer stock-outs, 12% margin improvement (illustrative).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train
python src/train.py

# Evaluate
python src/evaluate.py

# Serve API
uvicorn service.app:app --reload --port 8000

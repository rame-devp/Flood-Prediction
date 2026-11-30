# Flood Risk Prediction System - Eastern Sri Lanka

Your original scenario risk index module + a FastAPI backend + a React (Vite + Tailwind) frontend.

## What is new
- backend/   : FastAPI app that reuses scenario_risk_index.py (same formula, scenarios, locations)
- frontend/  : React dashboard (3 tabs)
- run_all.sh / run_all.bat : start both servers

## Original module (unchanged)
    pip install -r requirements.txt
    python scenario_risk_index.py
    python -m pytest test_risk_index.py -v

## Backend setup (first time)
    cd backend
    python -m venv venv
    source venv/bin/activate          # Windows: venv\Scripts\activate
    pip install -r requirements.txt
Copy your trained model to backend/lgbm_model.pkl (needed only for the "Predict Severity" tab).
Put eastern_sl_severity.csv in data/ (optional, shown in /health).

## Frontend setup (first time)
    cd frontend
    npm install

## Run both
Mac/Linux (from this folder):  ./run_all.sh
Windows (from this folder):    run_all.bat

Or two terminals:
    cd backend  && uvicorn main:app --reload --port 8001
    cd frontend && npm run dev

Frontend:  http://localhost:5173
Backend:   http://localhost:8001
API docs:  http://localhost:8001/docs

## API
- GET  /health        : server, model and dataset status
- GET  /locations     : the 6 project locations
- GET  /scenarios     : the 5 project scenarios
- GET  /risk-matrix   : all 30 location x scenario results
- POST /predict       : LightGBM severity from available numeric features (needs lgbm_model.pkl)
- POST /risk-index    : scenario risk index (project formula)
- GET  /figures/risk_index_heatmap.png and /figures/risk_index_bar_chart.png

## Train the severity model
From the project root, run:

    python filter_data.py
    python train_model.py

The model trains on available numeric features from the source dataset:
elevation_m, distance_to_river_m, rainfall_7d_mm and ndvi. The prediction API
uses its rainfall_mm request field for rainfall_7d_mm. The current filtered data
has no severity-1 examples, so the model cannot predict Medium until the training
data includes examples in that class.

## Backend tests
    cd backend
    python -m pytest test_risk_service.py -v

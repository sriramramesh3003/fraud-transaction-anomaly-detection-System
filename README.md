# SentinelFlow AI — Designing Fraudulent Transaction Detection Using Anomaly Detection Model

**Institution:** Rajalakshmi Institute of Technology (Autonomous)  
**Department:** Artificial Intelligence and Data Science (Academic Year 2026–2027, Semester III)  
**Course:** AL23311 – Artificial Intelligence (Mini Project)  
**Faculty In-Charge:** Mrs. KAVITHA.V  

## Project Structure
- `src/generate_dataset.py` — Reproducible synthetic transaction dataset generator (`data/transactions_raw.csv`, 5,020 raw records with duplicates, missing telemetry, and 4 fraud archetypes).
- `src/fraud_engine.py` — Data cleaning, IQR outlier profiling, feature engineering, `RobustScaler` + `OneHotEncoder`, and unsupervised anomaly detection (`IsolationForest`, `LocalOutlierFactor`, `Mahalanobis Distance`, and weighted `Hybrid Ensemble`).
- `src/generate_charts.py` — Generates publication-grade EDA and model evaluation figures (`reports/figures/*.png`).
- `src/generate_report.py` — Populates the official RIT AL23311 Word Mini Project Report template (`reports/AL23311_Mini_Project_Report.docx`).
- `app.py` & `static/` — FastAPI + HTML5/CSS3/Canvas decision-support web application.

## Quick Start
```bash
python src/generate_dataset.py
python src/fraud_engine.py
python src/generate_charts.py
python src/generate_report.py
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

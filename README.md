# FraudPost AI — Job Scam Detector

An end-to-end NLP and machine learning web application that classifies job postings as **Real** or **Fake** and estimates scam risk probability. Built with a modular `src/` pipeline, Flask backend, dark-navy UI, and Gunicorn for deployment.

## Features
- **Modular ML Pipeline**: Data ingestion, validation, TF-IDF vectorization (1–2 n-grams combined with metadata flags), and multi-model training across Scikit-learn, XGBoost, and CatBoost.
- **Inference Pipeline**: Reusable `PredictPipeline` with text cleaning, NLTK preprocessing, and serialized `artifacts/tfidf.pkl` + `artifacts/model.pkl`.
- **Flask Web App**: Dark-navy UI with scam risk meter, quick Real/Fake demo presets, and form reset.
- **Engineering Standards**: Centralized logging (`src/logger.py`), custom exceptions (`src/exception.py`), and artifact helpers (`src/utils.py`).

## Project Structure
fraudpost-ai/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── artifacts/
│   ├── model.pkl
│   └── tfidf.pkl
├── data/
│   └── cleaned_job_postings.csv
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── logger.py
│   ├── exception.py
│   ├── utils.py
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   └── pipeline/
│       └── predict_pipeline.py
├── static/
│   └── style.css
└── templates/
    └── index.html

## Setup & Local Run
1. Install dependencies:
   pip install -r requirements.txt
2. Train the pipeline (if `artifacts/model.pkl` and `artifacts/tfidf.pkl` are missing):
   python -m src.components.model_trainer
3. Verify inference:
   python -m src.pipeline.predict_pipeline
4. Run the Flask app:
   python app.py
   Open http://127.0.0.1:5000 in your browser.

## Deployment (Render)
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `gunicorn app:app`
- Ensure `artifacts/model.pkl` and `artifacts/tfidf.pkl` are available at runtime.

## Tech Stack
- **Backend & Serving**: Python, Flask, Gunicorn
- **ML & NLP**: Scikit-learn, XGBoost, CatBoost, NLTK, NumPy, Pandas, SciPy, Dill
- **Frontend & Tooling**: HTML5, CSS3, Matplotlib, Seaborn, Jupyter / IPyKernel
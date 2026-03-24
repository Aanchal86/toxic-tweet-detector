# Toxic Tweet Detector — Text Module

ML Lab 2026 | Text Dataset Module

## Models Used
- Logistic Regression (TF-IDF)
- BERT (bert-base-uncased)

## Dataset
Twitter Toxic Tweets — Kaggle (preprocessed)

## Setup

### 1. Install dependencies
pip install -r requirements.txt

### 2. Download models from Google Drive
Place these in the `models/` folder:
- lr_model.pkl
- tfidf_vectorizer.pkl
- config.json
- bert_model/ (folder)

### 3. Run Flask server
python app.py

### 4. Open browser
Go to http://127.0.0.1:5000

## Integration
This module exposes a `/predict` endpoint.
POST JSON: { "text": "your tweet here" }
Returns: { "lr": {...}, "bert": {...} }
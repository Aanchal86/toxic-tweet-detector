from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import re
import os
import json
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
import numpy as np

app = Flask(__name__)
CORS(app)

# ── Load config ───────────────────────────────────────────────────────
with open('models/config.json') as f:
    config = json.load(f)

LR_THRESHOLD   = config.get('lr_threshold',   0.3)
BERT_THRESHOLD = config.get('bert_threshold', 0.5)

# ── Load LR model ─────────────────────────────────────────────────────
lr    = pickle.load(open('models/lr_model.pkl',         'rb'))
tfidf = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
print("✅ Logistic Regression loaded!")

# ── Load BERT model ───────────────────────────────────────────────────
bert_model     = None
bert_tokenizer = None

try:
    from transformers import BertTokenizer, BertForSequenceClassification
    import torch

    bert_path = 'models/bert_model'
    if os.path.exists(bert_path):
        bert_tokenizer = BertTokenizer.from_pretrained(
            bert_path,
            local_files_only=True
        )
        bert_model = BertForSequenceClassification.from_pretrained(
            bert_path,
            local_files_only=True
        )
        bert_model.eval()
        print("✅ BERT loaded!")
    else:
        print("⚠️  BERT model folder not found — BERT predictions disabled.")
except Exception as e:
    print(f"⚠️  BERT load failed: {e}")

# ── Stop words ────────────────────────────────────────────────────────
stop_words = set(stopwords.words('english'))

# ── Clean function (same as Colab) ────────────────────────────────────
def clean_tweet(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ── Serve HTML ────────────────────────────────────────────────────────
@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

# ── Predict route ─────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    cleaned = clean_tweet(text)
    result  = {}

    # ── Logistic Regression prediction ──
    vec      = tfidf.transform([cleaned])
    lr_prob  = lr.predict_proba(vec)[0]
    lr_pred  = 1 if lr_prob[1] >= LR_THRESHOLD else 0
    result['lr'] = {
        'label':      'Toxic' if lr_pred == 1 else 'Non-Toxic',
        'confidence': round(float(max(lr_prob)) * 100),
        'toxicity':   round(float(lr_prob[1]) * 100),
        'accuracy':   91.9
    }

    # ── BERT prediction ──
    if bert_model and bert_tokenizer:
        try:
            import torch
            inputs = bert_tokenizer(
                text, return_tensors='pt',
                truncation=True, padding=True, max_length=128
            )
            with torch.no_grad():
                outputs = bert_model(**inputs)
                probs   = torch.softmax(outputs.logits, dim=1)[0]
                bert_prob_toxic = float(probs[1])
                bert_pred = 1 if bert_prob_toxic >= BERT_THRESHOLD else 0

            result['bert'] = {
                'label':      'Toxic' if bert_pred == 1 else 'Non-Toxic',
                'confidence': round(float(max(probs.tolist())) * 100),
                'toxicity':   round(bert_prob_toxic * 100),
                'accuracy':   91.5
            }
        except Exception as e:
            result['bert'] = {'error': str(e)}
    else:
        result['bert'] = {
            'label':      'Unavailable',
            'confidence': 0,
            'toxicity':   0,
            'accuracy':   91.5,
            'note':       'BERT model not loaded'
        }

    return jsonify(result)

# ── Health check for integration ──────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'module':  'text',
        'status':  'running',
        'models':  ['logistic_regression', 'bert'],
        'endpoint': '/predict'
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
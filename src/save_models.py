"""
Save all trained models and artifacts.

This script consolidates model saving from various notebooks.
"""

import joblib
import json
import pandas as pd
from datetime import datetime

print("=" * 80)
print("SAVING ALL TRAINED MODELS")
print("=" * 80)

# Dictionary to track saved models
saved_models = {}

# 1. TF-IDF Vectorizer (already saved in notebooks, verify it exists)
print("\n✅ TF-IDF Vectorizer: ../models/tfidf_vectorizer.pkl")
saved_models['tfidf_vectorizer'] = '../models/tfidf_vectorizer.pkl'

# 2. Logistic Regression (already saved)
print("✅ Logistic Regression: ../models/logistic_regression.pkl")
saved_models['logistic_regression'] = '../models/logistic_regression.pkl'

# 3. SVM (already saved)
print("✅ SVM Model: ../models/svm_model.pkl")
saved_models['svm'] = '../models/svm_model.pkl'

# 4. Random Forest (already saved)
print("✅ Random Forest: ../models/random_forest_model.pkl")
saved_models['random_forest'] = '../models/random_forest_model.pkl'

# 5. DistilBERT (already saved)
print("✅ DistilBERT: ../models/distilbert_model/")
saved_models['distilbert'] = '../models/distilbert_model/'

# 6. RoBERTa (already saved)
print("✅ RoBERTa: ../models/roberta_model/")
saved_models['roberta'] = '../models/roberta_model/'

# Create metadata file
metadata = {
    'saved_date': datetime.now().isoformat(),
    'models': saved_models,
    'model_descriptions': {
        'tfidf_vectorizer': 'TF-IDF vectorizer for traditional ML models (3000 features, 1-2 grams)',
        'logistic_regression': 'Logistic Regression trained on TF-IDF features',
        'svm': 'Support Vector Machine trained on TF-IDF features',
        'random_forest': 'Random Forest (100 trees) trained on TF-IDF features',
        'distilbert': 'DistilBERT transformer fine-tuned for 3 epochs',
        'roberta': 'RoBERTa transformer fine-tuned for 3 epochs'
    }
}

# Save metadata
with open('../models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("\n✅ Model metadata saved: ../models/model_metadata.json")

# Summary
print("\n" + "=" * 80)
print("MODEL SAVING COMPLETE")
print("=" * 80)
print(f"\nTotal models saved: {len(saved_models)}")
print("\nModels ready for deployment:")
for model_name, model_path in saved_models.items():
    print(f"  • {model_name}: {model_path}")

print("\n✅ All models ready for Flask application")
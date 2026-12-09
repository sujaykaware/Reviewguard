"""
REVIEWGUARD - Flask Backend
AI-Generated Product Review Detection & Research Analytics
Full implementation with all routes, APIs, and research pages
"""

import os
import sys
import json
import sqlite3
import csv
import io
from datetime import datetime

import joblib
import numpy as np
import pandas as pd     
from flask import Flask, render_template, request, jsonify, send_file

# ============================================================
# 1. PROJECT PATHS AND FLASK CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATABASE_DIR = os.path.join(BASE_DIR, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "reviewguard.db")

# ============================================================
# DATASET CONFIGURATION - PRODUCT CATEGORIES
# ============================================================

DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "reviews.csv"),
    os.path.join(BASE_DIR, "data", "reviews.csv"),
    os.path.join(BASE_DIR, "data", "raw", "reviews.csv"),
    os.path.join(BASE_DIR, "datasets", "reviews.csv"),
    os.path.join(BASE_DIR, "data", "processed", "reviews.csv"),
]


def load_product_categories():
    """
    Load unique product categories from the actual reviews.csv dataset.
    Returns an alphabetically sorted list of valid categories.
    """
    for dataset_path in DATASET_CANDIDATES:
        if not os.path.isfile(dataset_path):
            continue

        try:
            df = pd.read_csv(dataset_path)

            if "category" not in df.columns:
                app.logger.warning(
                    "Missing category column in %s. Found columns: %s",
                    dataset_path,
                    list(df.columns)
                )
                continue

            category_series = (
                df["category"]
                .dropna()
                .astype(str)
                .str.strip()
            )

            categories = sorted({
                value
                for value in category_series.tolist()
                if value and value.lower() != "nan"
            }, key=str.casefold)

            app.logger.info(
                "Loaded %d categories from %s",
                len(categories),
                dataset_path
            )

            return categories

        except Exception:
            app.logger.exception(
                "Failed to read dataset: %s",
                dataset_path
            )

    app.logger.warning(
        "Could not find a usable reviews.csv dataset. "
        "Check DATASET_CANDIDATES and the category column."
    )
    return []

os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR
)

app.config["JSON_SORT_KEYS"] = False

# Import project-specific modules
try:
    from preprocessing import clean_text
    from features import LinguisticFeatureExtractor
except ImportError as e:
    raise ImportError(
        f"Could not import project modules from {SRC_DIR}. "
        f"Check src/preprocessing.py and src/features.py. Details: {e}"
    ) from e

# ============================================================
# 2. LOAD TRAINED MODELS
# ============================================================

print("=" * 60)
print("REVIEWGUARD: LOADING TRAINED MODELS")
print("=" * 60)


def load_model(filename):
    """Load a trained model using its absolute project path."""
    path = os.path.join(MODEL_DIR, filename)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Missing model file: {path}\n"
            "Check the models folder and your saved model filenames."
        )

    model = joblib.load(path)
    print(f"✓ Loaded: {filename}")
    return model


try:
    tfidf_vectorizer = load_model("tfidf_vectorizer.pkl")
    lr_model = load_model("logistic_regression.pkl")
    svm_model = load_model("svm_model.pkl")
    rf_model = load_model("random_forest_model.pkl")

    linguistic_extractor = LinguisticFeatureExtractor()

    print("\n✓ All required models loaded successfully.\n")

except Exception as e:
    print(f"\n✗ MODEL INITIALIZATION FAILED: {e}")
    raise

# ============================================================
# 3. DATABASE INITIALIZATION AND FUNCTIONS
# ============================================================

def get_db_connection():
    """Create a connection to the ReviewGuard SQLite database."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the predictions table if it does not exist."""
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                review_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_used TEXT NOT NULL,
                product_category TEXT,
                rating INTEGER
            )
        """)
        conn.commit()


def save_prediction(
    review_text,
    prediction,
    confidence,
    model_used,
    product_category=None,
    rating=None
):
    """Save a prediction to SQLite."""
    try:
        with get_db_connection() as conn:
            conn.execute("""
                INSERT INTO predictions (
                    timestamp,
                    review_text,
                    prediction,
                    confidence,
                    model_used,
                    product_category,
                    rating
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                review_text,
                prediction,
                float(confidence),
                model_used,
                product_category,
                rating
            ))
            conn.commit()

        return True

    except sqlite3.Error as e:
        app.logger.exception("Could not save prediction: %s", e)
        return False


init_db()

# ============================================================
# 4. PREDICTION HELPER FUNCTIONS
# ============================================================

def is_ai_label(label):
    """
    Assumption: training labels are 1 = AI and 0 = human.
    Update this function if your training labels are different.
    """
    if isinstance(label, str):
        return label.strip().lower() in {
            "1", "ai", "ai-generated", "ai generated", "cg"
        }

    return bool(label == 1)


def get_probability_for_ai(model, X):
    """Return AI probability only when predict_proba is available."""
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(X)[0]
    classes = list(model.classes_)

    ai_indices = [
        i for i, label in enumerate(classes)
        if is_ai_label(label)
    ]

    if not ai_indices:
        raise ValueError(
            "AI class not found in model.classes_. "
            "Check your training labels."
        )

    return float(probabilities[ai_indices[0]])


def predict_review(review_text):
    """Analyze a review using three trained ML models."""

    cleaned_text = clean_text(review_text)

    if not cleaned_text or not cleaned_text.strip():
        return {
            "error": "Review text is empty after preprocessing."
        }

    # Transform using the SAME fitted vectorizer used in training.
    X_tfidf = tfidf_vectorizer.transform([cleaned_text])

    predictions = {}

    # Logistic Regression
    lr_label = lr_model.predict(X_tfidf)[0]
    lr_probability = get_probability_for_ai(lr_model, X_tfidf)

    predictions["logistic_regression"] = {
        "prediction": "ai" if is_ai_label(lr_label) else "human",
        "confidence": lr_probability
    }

    # Support Vector Machine
    svm_label = svm_model.predict(X_tfidf)[0]

    svm_result = {
        "prediction": "ai" if is_ai_label(svm_label) else "human",
        "confidence": None
    }

    # An SVM decision score is not a calibrated probability.
    if hasattr(svm_model, "decision_function"):
        score = np.asarray(
            svm_model.decision_function(X_tfidf)
        ).reshape(-1)

        svm_result["decision_score"] = float(score[0])

    predictions["svm"] = svm_result

    # Random Forest
    rf_label = rf_model.predict(X_tfidf)[0]
    rf_probability = get_probability_for_ai(rf_model, X_tfidf)

    predictions["random_forest"] = {
        "prediction": "ai" if is_ai_label(rf_label) else "human",
        "confidence": rf_probability
    }

    # Majority-vote ensemble
    votes = sum(
        1 for result in predictions.values()
        if result["prediction"] == "ai"
    )

    ensemble_prediction = "ai" if votes >= 2 else "human"

    # This is a vote ratio, NOT a calibrated probability.
    ensemble_vote_ratio = votes / len(predictions)

    # Linguistic features
    linguistic_features = linguistic_extractor.extract_all_features(
        cleaned_text
    )

    # Convert NumPy values to JSON-compatible Python values.
    if isinstance(linguistic_features, dict):
        linguistic_features = {
            str(k): (
                v.item() if isinstance(v, np.generic)
                else v
            )
            for k, v in linguistic_features.items()
        }

    return {
        "review_text": review_text,
        "cleaned_text": cleaned_text,
        "review_length": len(cleaned_text.split()),
        "ensemble_prediction": ensemble_prediction,
        "ensemble_confidence": ensemble_vote_ratio,
        "ensemble_vote_ratio": ensemble_vote_ratio,
        "model_predictions": predictions,
        "linguistic_indicators": linguistic_features
    }

# ============================================================
# 5. WEB PAGES - MAIN ROUTES
# ============================================================

@app.route("/", methods=["GET"])
def index():
    """Homepage."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "index.html")):
        return (
            "ReviewGuard is running, but templates/index.html is missing.",
            500
        )

    return render_template("index.html")

@app.route("/analyze", methods=["GET"])
def analyze_page():
    categories = load_product_categories()

    return render_template(
        "analyze.html",
        categories=categories
    )
    if not os.path.isfile(template_path):
        return "templates/analyze.html is missing.", 500

    categories = load_product_categories()

    return render_template(
        "analyze.html",
        categories=categories
    )


@app.route("/dashboard", methods=["GET"])
def dashboard():
    """Research dashboard."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "dashboard.html")):
        return "templates/dashboard.html is missing.", 500

    return render_template("dashboard.html")

# ============================================================
# 6. WEB PAGES - RESEARCH MODULES
# ============================================================

@app.route("/cross-llm", methods=["GET"])
def cross_llm():
    """Cross-LLM Generalization research page."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "cross_llm.html")):
        return "templates/cross_llm.html is missing.", 500
    return render_template("cross_llm.html")


@app.route("/robustness", methods=["GET"])
def robustness():
    """Adversarial Robustness research page."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "robustness.html")):
        return "templates/robustness.html is missing.", 500
    return render_template("robustness.html")


@app.route("/features", methods=["GET"])
def features():
    """Feature Analysis research page."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "features.html")):
        return "templates/features.html is missing.", 500
    return render_template("features.html")


@app.route("/error-analysis", methods=["GET"])
def error_analysis():
    """Error Analysis research page."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "error_analysis.html")):
        return "templates/error_analysis.html is missing.", 500
    return render_template("error_analysis.html")


@app.route("/history", methods=["GET"])
def history_page():
    """Analysis History page (database-backed)."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "history.html")):
        return "templates/history.html is missing.", 500
    return render_template("history.html")


@app.route("/reports", methods=["GET"])
def reports():
    """Research Reports page."""
    if not os.path.isfile(os.path.join(TEMPLATE_DIR, "reports.html")):
        return "templates/reports.html is missing.", 500
    return render_template("reports.html")

# ============================================================
# 7. PREDICTION API
# ============================================================

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Main prediction endpoint.
    
    Request JSON:
        {
            "review_text": "string",
            "product_category": "string (optional)",
            "rating": integer 1-5 (optional)
        }
    
    Response JSON:
        {
            "review_text": "string",
            "cleaned_text": "string",
            "review_length": integer,
            "ensemble_prediction": "ai" | "human",
            "ensemble_confidence": float 0-1,
            "model_predictions": {...},
            "linguistic_indicators": {...}
        }
    """
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Send a valid JSON object."
        }), 400

    review_text = data.get("review_text", "")

    if not isinstance(review_text, str):
        return jsonify({
            "error": "review_text must be a string."
        }), 400

    review_text = review_text.strip()

    if len(review_text) < 10:
        return jsonify({
            "error": "Review text must contain at least 10 characters."
        }), 400

    if len(review_text) > 5000:
        return jsonify({
            "error": "Review text must not exceed 5000 characters."
        }), 400

    product_category = data.get("product_category")
    rating = data.get("rating")

    if rating is not None:
        try:
            rating = int(rating)
        except (TypeError, ValueError):
            return jsonify({"error": "Rating must be an integer from 1 to 5."}), 400

        if rating < 1 or rating > 5:
            return jsonify({"error": "Rating must be between 1 and 5."}), 400

    try:
        result = predict_review(review_text)

        if "error" in result:
            return jsonify(result), 400

        # Save to database
        save_prediction(
            review_text=review_text,
            prediction=result["ensemble_prediction"],
            confidence=result["ensemble_vote_ratio"],
            model_used="ensemble",
            product_category=product_category,
            rating=rating
        )

        return jsonify(result), 200

    except Exception as e:
        app.logger.exception("Prediction failed: %s", e)
        return jsonify({
            "error": "Prediction failed. Check the Flask terminal for details."
        }), 500

# ============================================================
# 8. HEALTH CHECK
# ============================================================

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "models_loaded": True,
        "timestamp": datetime.now().isoformat()
    }), 200

# ============================================================
# 9. PREDICTION HISTORY API
# ============================================================

@app.route("/api/history", methods=["GET"])
def history():
    """Retrieve prediction history (last 50 records)."""
    try:
        with get_db_connection() as conn:
            rows = conn.execute("""
                SELECT *
                FROM predictions
                ORDER BY timestamp DESC
                LIMIT 50
            """).fetchall()

        history_data = []

        for row in rows:
            item = dict(row)
            # Truncate review text for display
            item["review_text"] = item["review_text"][:100]
            history_data.append(item)

        return jsonify(history_data), 200

    except sqlite3.Error as e:
        app.logger.exception("Could not retrieve history: %s", e)
        return jsonify({"error": "Could not retrieve prediction history."}), 500

# ============================================================
# 10. STATISTICS API
# ============================================================

@app.route("/api/stats", methods=["GET"])
def stats():
    """Get current prediction statistics."""
    try:
        with get_db_connection() as conn:
            # Total predictions
            total = conn.execute(
                "SELECT COUNT(*) FROM predictions"
            ).fetchone()[0]

            # AI predictions
            ai_count = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE prediction = 'ai'"
            ).fetchone()[0]

            # Human predictions
            human_count = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE prediction = 'human'"
            ).fetchone()[0]

            # Average confidence
            avg_confidence = conn.execute(
                "SELECT AVG(confidence) FROM predictions"
            ).fetchone()[0] or 0.0

        return jsonify({
            "total_predictions": total,
            "ai_predictions": ai_count,
            "human_predictions": human_count,
            "average_confidence": float(avg_confidence)
        }), 200

    except sqlite3.Error as e:
        app.logger.exception("Could not retrieve statistics: %s", e)
        return jsonify({"error": "Could not retrieve statistics."}), 500

# ============================================================
# 11. ANALYTICS API
# ============================================================

@app.route("/api/analytics/distribution", methods=["GET"])
def analytics_distribution():
    """Get prediction distribution for charts."""
    try:
        with get_db_connection() as conn:
            # Distribution by prediction class
            dist = conn.execute("""
                SELECT prediction, COUNT(*) as count
                FROM predictions
                GROUP BY prediction
            """).fetchall()
            
            # Confidence ranges
            conf_ranges = conn.execute("""
                SELECT 
                    CASE 
                        WHEN confidence < 0.6 THEN 'Low (< 60%)'
                        WHEN confidence < 0.8 THEN 'Medium (60-80%)'
                        ELSE 'High (> 80%)'
                    END as range,
                    COUNT(*) as count
                FROM predictions
                GROUP BY range
            """).fetchall()
        
        return jsonify({
            "prediction_distribution": [
                {"prediction": row[0], "count": row[1]} 
                for row in dist
            ],
            "confidence_distribution": [
                {"range": row[0], "count": row[1]} 
                for row in conf_ranges
            ]
        }), 200
    
    except Exception as e:
        app.logger.exception("Analytics failed: %s", e)
        return jsonify({"error": "Analytics failed"}), 500

# ============================================================
# 12. REPORTS - CSV EXPORT
# ============================================================

@app.route("/api/reports/predictions-csv", methods=["GET"])
def export_predictions_csv():
    """Export prediction history as CSV file."""
    try:
        with get_db_connection() as conn:
            rows = conn.execute("""
                SELECT id, timestamp, review_text, prediction, 
                       confidence, model_used, product_category, rating
                FROM predictions
                ORDER BY timestamp DESC
            """).fetchall()
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow([
            "ID", "Timestamp", "Review Text", "Prediction", 
            "Confidence %", "Model", "Category", "Rating"
        ])
        
        # Write rows
        for row in rows:
            writer.writerow([
                row[0],
                row[1],
                row[2][:100] if row[2] else "",
                row[3],
                f"{row[4]:.1%}" if row[4] else "N/A",
                row[5],
                row[6] or "N/A",
                row[7] or "N/A"
            ])
        
        csv_data = output.getvalue()
        
        return (
            csv_data,
            200,
            {
                "Content-Disposition": "attachment;filename=reviewguard_predictions.csv",
                "Content-Type": "text/csv; charset=utf-8"
            }
        )
    
    except Exception as e:
        app.logger.exception("CSV export failed: %s", e)
        return jsonify({"error": "CSV export failed"}), 500


# ============================================================
# 13. REPORTS - JSON METRICS EXPORT
# ============================================================

@app.route("/api/reports/metrics-json", methods=["GET"])
def export_metrics_json():
    """Export current metrics as JSON file."""
    try:
        with get_db_connection() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM predictions"
            ).fetchone()[0]
            
            ai_count = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE prediction = 'ai'"
            ).fetchone()[0]
            
            avg_conf = conn.execute(
                "SELECT AVG(confidence) FROM predictions"
            ).fetchone()[0] or 0.0
        
        report = {
            "generated_at": datetime.now().isoformat(),
            "total_predictions": total,
            "ai_predictions": ai_count,
            "human_predictions": total - ai_count,
            "average_confidence": float(avg_conf),
            "ai_detection_rate": (ai_count / total * 100) if total > 0 else 0.0
        }
        
        return (
            json.dumps(report, indent=2),
            200,
            {
                "Content-Disposition": "attachment;filename=reviewguard_metrics.json",
                "Content-Type": "application/json; charset=utf-8"
            }
        )
    
    except Exception as e:
        app.logger.exception("JSON export failed: %s", e)
        return jsonify({"error": "JSON export failed"}), 500

# ============================================================
# 14. ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    # API requests should receive JSON, not an HTML template.
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404

    # Return simple HTML for page not found
    return (
        "<!DOCTYPE html>"
        "<html>"
        "<head><title>404 - ReviewGuard</title></head>"
        "<body style='font-family: Arial; padding: 40px; text-align: center;'>"
        "<h1>404 - Page Not Found</h1>"
        "<p>The requested page does not exist.</p>"
        "<a href='/'>Return to Home</a>"
        "</body>"
        "</html>",
        404,
        {"Content-Type": "text/html; charset=utf-8"}
    )


@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error."}), 500

    return (
        "<!DOCTYPE html>"
        "<html>"
        "<head><title>500 - Server Error</title></head>"
        "<body style='font-family: Arial; padding: 40px; text-align: center;'>"
        "<h1>500 - Internal Server Error</h1>"
        "<p>Something went wrong. Check the Flask terminal for details.</p>"
        "</body>"
        "</html>",
        500,
        {"Content-Type": "text/html; charset=utf-8"}
    )


# ============================================================
# 15. FAVICON
# ============================================================

@app.route("/favicon.ico")
def favicon():
    """Return empty favicon (prevents 404 errors)."""
    return "", 204

# ============================================================
# 16. STARTUP AND CONFIGURATION
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("REVIEWGUARD - FLASK SERVER")
    print("=" * 70)
    print("\n🚀 Server starting...\n")
    print("📱 Web Interface: http://127.0.0.1:5000")
    print("🏥 Health Check:  http://127.0.0.1:5000/api/health")
    print("📊 API Predict:   POST http://127.0.0.1:5000/api/predict")
    print("📈 Statistics:    http://127.0.0.1:5000/api/stats")
    print("📋 History:       http://127.0.0.1:5000/api/history")
    print("\n🛑 Press Ctrl+C to stop.\n")
    print("=" * 70 + "\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=True
    )
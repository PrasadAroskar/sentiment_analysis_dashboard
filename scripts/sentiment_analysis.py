"""Train, persist, predict, and evaluate the three-class sentiment model."""
# Import paths and model persistence.
from pathlib import Path
import joblib
import pandas as pd
# Import sklearn text features, classifier, and evaluation tools.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
# Import the shared text preprocessing function.
from scripts.data_preprocessing import preprocess_text
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
DATA_PATH = ROOT / "data" / "raw_data" / "sample_reviews.csv"

def build_pipeline():
    """Build TF-IDF and Logistic Regression as one reusable pipeline."""
    # TF-IDF converts cleaned words and bigrams into numeric features.
    vectorizer = TfidfVectorizer(preprocessor=preprocess_text, tokenizer=str.split,
                                 token_pattern=None, ngram_range=(1, 2), max_features=10000)
    # Balanced Logistic Regression supports positive, negative, and neutral classes.
    classifier = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])

def train_model(path=None):
    """Train the model from a labeled CSV and save it under models/."""
    # Load the included sample data unless another labeled CSV is provided.
    df = pd.read_csv(path or DATA_PATH).dropna(subset=["text", "sentiment"])
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[df["sentiment"].isin(["positive", "negative", "neutral"])]
    if df["sentiment"].nunique() != 3:
        raise ValueError("Training data must contain positive, negative, and neutral labels.")
    # Fit and persist the model pipeline.
    model = build_pipeline()
    model.fit(df["text"].astype(str), df["sentiment"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model

def load_model():
    """Load saved model, creating it from the sample data on first run."""
    if not MODEL_PATH.exists(): train_model()
    return joblib.load(MODEL_PATH)

def predict_sentiments(texts, model=None):
    """Return predicted labels and maximum class probabilities."""
    model = model or load_model()
    # Run classification and calculate confidence from class probabilities.
    probabilities = model.predict_proba([str(t or "") for t in texts])
    labels = model.classes_[probabilities.argmax(axis=1)]
    return labels.tolist(), probabilities.max(axis=1).tolist()

def evaluate_model(path=None):
    """Evaluate a stratified held-out split and return common classification metrics."""
    # Load and prepare labeled data.
    df = pd.read_csv(path or DATA_PATH).dropna(subset=["text", "sentiment"])
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    # Split examples so all sentiment classes appear in both sets.
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"].astype(str), df["sentiment"], test_size=0.30,
        random_state=42, stratify=df["sentiment"])
    # Train only on the training portion and score the held-out records.
    model = build_pipeline()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return {"accuracy": float(accuracy_score(y_test, pred)),
            "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, pred,
                labels=["negative", "neutral", "positive"]).tolist(),
            "labels": ["negative", "neutral", "positive"], "test_rows": len(y_test)}

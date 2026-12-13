"""Flask web application for the sentiment analysis dashboard."""
# Import built-in helpers for files, JSON, timing, and timestamps.
import json, re, time
from io import StringIO
from pathlib import Path
from datetime import datetime
# Import Flask routing, forms, messages, and JSON responses.
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
# Import safe upload filename handling.
from werkzeug.utils import secure_filename
# Import pandas and project NLP modules.
import pandas as pd
from scripts.data_preprocessing import load_text_csv
from scripts.sentiment_analysis import load_model, predict_sentiments
from scripts.dashboard import build_charts

# Define project folders and create persistent storage directories.
ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "data" / "uploads"
PROCESSED = ROOT / "data" / "processed_data"
HISTORY = PROCESSED / "analysis_history.csv"
FEEDBACK = PROCESSED / "feedback.json"
UPLOADS.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)
# Initialize Flask and limit uploads to 10 MB.
app = Flask(__name__)
app.secret_key = "local-course-project-secret"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
# Train or load the sample model when the app starts.
MODEL = load_model()

def save_history(df):
    """Append analyzed rows without joining onto a missing final newline."""
    # Keep each record on its own line, including after a spreadsheet save.
    if HISTORY.exists() and HISTORY.stat().st_size:
        with HISTORY.open("rb+") as file:
            file.seek(-1, 2)
            if file.read(1) not in (b"\n", b"\r"):
                file.write(b"\n")
    # Save only columns used by the dashboard.
    df[["text", "date", "sentiment", "confidence"]].to_csv(
        HISTORY, mode="a", header=not HISTORY.exists(), index=False)

def get_history():
    """Read history and repair a record boundary lost during a spreadsheet save."""
    columns = ["text", "date", "sentiment", "confidence"]
    if not HISTORY.exists():
        return pd.DataFrame(columns=columns)

    raw = HISTORY.read_text(encoding="utf-8-sig")
    # A missing newline can join a confidence value directly to a quoted next comment.
    repaired_text, boundaries = re.subn(
        r'(\d+\.\d+)(?="[^"\n]+",\d{4}-\d{2}-\d{2})', r"\1\n", raw)
    df = pd.read_csv(StringIO(repaired_text), parse_dates=["date"])
    df.columns = [str(column).strip().lstrip("\ufeff").lower() for column in df.columns]
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError("Analysis history is missing columns: " + ", ".join(missing))
    df = df[columns]
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df = df.dropna(subset=["text", "date", "confidence"]).reset_index(drop=True)

    # Rewrite only when repairing the damaged row boundary, keeping the recovered rows.
    if boundaries:
        df.to_csv(HISTORY, index=False)
    return df

def get_feedback():
    """Read saved user feedback without failing on a missing file."""
    if not FEEDBACK.exists(): return []
    try: return json.loads(FEEDBACK.read_text(encoding="utf-8"))
    except (ValueError, OSError): return []

@app.route("/")
def home():
    """Render dashboard metrics, charts, and recent analysis records."""
    # Read saved results and calculate headline metrics.
    df = get_history()
    total = len(df)
    positive = int((df["sentiment"] == "positive").sum()) if total else 0
    negative = int((df["sentiment"] == "negative").sum()) if total else 0
    neutral = int((df["sentiment"] == "neutral").sum()) if total else 0
    # Generate charts only after the first record is analyzed.
    charts = build_charts(df) if total else ("", "", "")
    recent = df.tail(10).iloc[::-1].to_dict("records") if total else []
    return render_template("index.html", total=total, positive=positive,
        negative=negative, neutral=neutral, charts=charts, recent=recent,
        feedback_count=len(get_feedback()))

@app.route("/analyze", methods=["POST"])
def analyze():
    """Classify a single comment and save its prediction."""
    text = request.form.get("text", "").strip()
    if not text:
        flash("Enter text before analyzing.", "warning")
        return redirect(url_for("home"))
    # Measure model response time.
    start = time.perf_counter()
    labels, confidence = predict_sentiments([text], MODEL)
    elapsed = time.perf_counter() - start
    # Save the text, prediction, confidence, and current timestamp.
    row = pd.DataFrame([{"text": text, "date": datetime.now(),
                         "sentiment": labels[0], "confidence": confidence[0]}])
    save_history(row)
    flash(f"Sentiment: {labels[0].title()} | Confidence: {confidence[0]:.1%} | Response: {elapsed:.4f}s", "success")
    return redirect(url_for("home"))

@app.route("/upload", methods=["POST"])
def upload():
    """Upload a CSV, predict sentiment for each row, and save results."""
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        flash("Choose a CSV file.", "warning")
        return redirect(url_for("home"))
    filename = secure_filename(uploaded.filename)
    if not filename.lower().endswith(".csv"):
        flash("Only CSV files are accepted.", "danger")
        return redirect(url_for("home"))
    # Save the file using a sanitized filename.
    path = UPLOADS / filename
    uploaded.save(path)
    try:
        # Validate the CSV and generate predictions.
        df = load_text_csv(path)
        start = time.perf_counter()
        labels, confidence = predict_sentiments(df["text"].tolist(), MODEL)
        elapsed = time.perf_counter() - start
        df["sentiment"] = labels
        df["confidence"] = confidence
        # Persist processed results and dashboard history.
        df.to_csv(PROCESSED / f"{path.stem}_analyzed.csv", index=False)
        save_history(df)
        flash(f"Analyzed {len(df)} rows in {elapsed:.3f} seconds.", "success")
    except Exception as error:
        flash(f"Could not process CSV: {error}", "danger")
    return redirect(url_for("home"))

@app.route("/feedback", methods=["POST"])
def feedback():
    """Save a dashboard rating and optional written comment."""
    try:
        rating = int(request.form.get("rating", ""))
        if rating not in range(1, 6): raise ValueError
    except ValueError:
        flash("Choose a rating from 1 to 5.", "warning")
        return redirect(url_for("home"))
    # Append feedback with a timestamp.
    records = get_feedback()
    records.append({"rating": rating, "comments": request.form.get("comments", ""),
                    "created_at": datetime.now().isoformat(timespec="seconds")})
    FEEDBACK.write_text(json.dumps(records, indent=2), encoding="utf-8")
    flash("Thank you. Feedback saved.", "success")
    return redirect(url_for("home"))

@app.route("/api/results")
def api_results():
    """Return saved analysis results in JSON format."""
    df = get_history()
    return jsonify({"count": len(df), "results": df.fillna("").to_dict("records")})

@app.route("/health")
def health():
    """Expose a basic health-check endpoint for local testing."""
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})

if __name__ == "__main__":
    # Start a local-only server; debug mode is disabled.
    app.run(host="127.0.0.1", port=5000, debug=False)

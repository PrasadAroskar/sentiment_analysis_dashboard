# W14 Project 3 — Sentiment Analysis Dashboard

This local Flask application follows the Chapter 13 project workflow: text collection, preprocessing, TF-IDF, sentiment classification, dashboard visualization, CSV uploads, feedback, evaluation, and local execution.

## Features
- Upload a CSV containing a `text` column (optional `date` column).
- Normalize and tokenize text, remove stopwords, lemmatize when WordNet is available, and create TF-IDF features.
- Classify feedback as positive, negative, or neutral using Logistic Regression.
- Visualize sentiment distribution, trends over time, and average confidence with Plotly.
- Store analysis history and user feedback locally.
- Evaluate accuracy, precision, recall, F1-score, confusion matrix, and response time.
- Includes a clearly identified manufactured sample dataset in `data/raw_data/sample_reviews.csv`.

## Folder structure
`data/raw_data/`, `data/processed_data/`, `data/uploads/`, `models/`, `scripts/`, `templates/`, `static/css/`, `static/js/`, `app.py`, `requirements.txt`, `evaluate_models.py`, `evaluate_response_time.py`, and `tests/`.

## Run on macOS
```bash
conda activate nlp311
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000. On first launch, the starter model is trained and saved automatically.

## Evaluate and test
```bash
python evaluate_models.py
python -m unittest discover -s tests -v
```
For response time, keep the Flask app running in one terminal and run `python evaluate_response_time.py` in another.

## CSV format
```csv
text,date
"I love the quality and service.",2026-12-01
"The product arrived broken.",2026-12-02
"My order shipped yesterday.",2026-12-03
```

## Implementation note
The book describes both Logistic Regression and an optional LSTM. This project implements the traditional Logistic Regression option to keep setup lightweight on macOS and to avoid TensorFlow downloads. It uses three sentiment classes to meet the chapter's dashboard requirement. The sample CSV is manufactured educational data, not real customer feedback. Replace it with a larger representative labeled dataset before drawing real-world conclusions. No paid API or hosting is required. The app runs locally. Plotly and Bootstrap load from public CDNs, so the charts and styling need internet access.

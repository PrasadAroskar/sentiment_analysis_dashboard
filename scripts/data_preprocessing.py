"""Text preprocessing and CSV validation for the sentiment dashboard."""
# Import regular expressions for tokenization.
import re
# Import pandas for CSV processing.
import pandas as pd
# Import sklearn's built-in stopwords to avoid downloads.
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
# Import NLTK lemmatizer; use a fallback if its corpus is unavailable.
from nltk.stem import WordNetLemmatizer
STOP_WORDS = set(ENGLISH_STOP_WORDS)
LEMMATIZER = WordNetLemmatizer()

def preprocess_text(text):
    """Lowercase, tokenize, remove stopwords, and lemmatize text."""
    # Convert the value to lowercase and extract alphabetic tokens.
    tokens = re.findall(r"[a-z]+", str(text or "").lower())
    # Remove common stopwords.
    tokens = [word for word in tokens if word not in STOP_WORDS]
    cleaned = []
    for word in tokens:
        try:
            # Use WordNet lemmatization when the corpus is installed.
            cleaned.append(LEMMATIZER.lemmatize(word))
        except LookupError:
            # Apply a small suffix fallback so no download is required.
            if len(word) > 5 and word.endswith("ing"): word = word[:-3]
            elif len(word) > 4 and word.endswith("ed"): word = word[:-2]
            elif len(word) > 4 and word.endswith("s"): word = word[:-1]
            cleaned.append(word)
    return " ".join(cleaned)

def load_text_csv(path):
    """Load CSV and require a text column; add a date if missing."""
    # Detect comma, semicolon, or tab delimiters used by spreadsheet locales.
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    # Normalize headers so BOMs, capitalization, and surrounding spaces do not hide fields.
    df.columns = [str(column).strip().lstrip("\ufeff").lower() for column in df.columns]
    # Accept common alternatives to the text column.
    if "text" not in df.columns:
        matches = [c for c in df.columns if c in {"review", "comment", "content"}]
        if matches: df = df.rename(columns={matches[0]: "text"})
    if "text" not in df.columns:
        raise ValueError("CSV must contain a text column (or review, comment, content).")
    # Remove empty rows and normalize date values.
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    if "date" not in df.columns: df["date"] = pd.Timestamp.today()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").fillna(pd.Timestamp.today())
    return df.reset_index(drop=True)

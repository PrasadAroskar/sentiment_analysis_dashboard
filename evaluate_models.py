"""Print held-out model accuracy, classification report, and confusion matrix."""
# Import JSON formatting and the reusable evaluator.
import json
from scripts.sentiment_analysis import evaluate_model
if __name__ == "__main__":
    # Evaluate a stratified test split of the included labeled sample dataset.
    result = evaluate_model()
    print("Test rows:", result["test_rows"])
    print("Accuracy:", round(result["accuracy"], 3))
    print("Labels:", result["labels"])
    print("Confusion matrix:", json.dumps(result["confusion_matrix"]))
    print("Classification report:", json.dumps(result["report"], indent=2))

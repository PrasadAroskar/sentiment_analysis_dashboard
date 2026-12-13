"""Measure the local Flask analysis endpoint response time."""
# Import timing and HTTP request support.
import time
import requests
if __name__ == "__main__":
    # Prepare a representative positive review for analysis.
    payload = {"text": "This product is excellent and the service was helpful."}
    start = time.perf_counter()
    # Send a request to the local app; start app.py before running this script.
    response = requests.post("http://127.0.0.1:5000/analyze", data=payload, timeout=15)
    elapsed = time.perf_counter() - start
    print("HTTP status:", response.status_code)
    print(f"Response time: {elapsed:.4f} seconds")

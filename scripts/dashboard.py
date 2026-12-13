"""Create Plotly charts for the Flask dashboard."""
# Import Plotly and pandas for interactive data visualizations.
import plotly.express as px
import pandas as pd

def build_charts(df):
    """Return HTML fragments for sentiment distribution and trends."""
    # Normalize date values for grouping.
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    # Count each sentiment class for a donut chart.
    counts = data["sentiment"].value_counts().rename_axis("sentiment").reset_index(name="count")
    pie = px.pie(counts, names="sentiment", values="count",
                 title="Sentiment Distribution", hole=0.4)
    # Group records by day and sentiment for the trend chart.
    trends = data.groupby([pd.Grouper(key="date", freq="D"), "sentiment"]).size().reset_index(name="count")
    line = px.line(trends, x="date", y="count", color="sentiment",
                   markers=True, title="Sentiment Trends Over Time")
    # Show mean model confidence for each sentiment.
    confidence = data.groupby("sentiment", as_index=False)["confidence"].mean()
    bars = px.bar(confidence, x="sentiment", y="confidence",
                  title="Average Model Confidence", range_y=[0, 1])
    return (pie.to_html(full_html=False, include_plotlyjs="cdn"),
            line.to_html(full_html=False, include_plotlyjs=False),
            bars.to_html(full_html=False, include_plotlyjs=False))

"""Interactive web visualizer for the social-media engagement dataset.

Run from the project folder:
    python app.py
Then open http://localhost:8050
"""

from __future__ import annotations

import io
import json
import os
from html import escape
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")  # Generate charts on the web server; no desktop window is needed.
import matplotlib.pyplot as plt
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "synthetic_social_media_engagement.csv"
APP_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"
MODEL_FILE = APP_DIR / "models" / "reach_model.joblib"
BLUE, GREEN, ORANGE, PURPLE = "#2563eb", "#16a34a", "#ea580c", "#7c3aed"


@lru_cache(maxsize=1)
def load_data() -> pd.DataFrame:
    """Load, clean and prepare the CSV using Pandas."""
    frame = pd.read_csv(DATA_FILE, parse_dates=["post_date"])
    numeric_columns = ["followers_count", "likes", "comments", "shares", "engagement_rate"]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    frame["has_media"] = frame["has_media"].astype(str).str.lower().eq("true")
    frame = frame.dropna(subset=numeric_columns + ["topic", "post_date"])
    frame["day_of_week"] = frame["post_date"].dt.day_name()
    frame["month"] = frame["post_date"].dt.to_period("M").astype(str)
    frame["total_actions"] = frame[["likes", "comments", "shares"]].sum(axis=1)
    return frame


@lru_cache(maxsize=1)
def reach_model() -> tuple[Pipeline, float, float]:
    """Train a simple supervised classifier for high-reach posts.

    A post is labelled "high reach" when its engagement rate is in the highest
    25% of this dataset.  The model learns from post topic, day, media, and
    follower count.  It returns a probability, not a guarantee.
    """
    dataset_modified = DATA_FILE.stat().st_mtime_ns
    if MODEL_FILE.exists():
        try:
            saved_model = joblib.load(MODEL_FILE)
            if saved_model["dataset_modified"] == dataset_modified:
                return saved_model["model"], saved_model["threshold"], saved_model["baseline"]
        except (KeyError, OSError, ValueError):
            # A missing/corrupted or outdated model is safely rebuilt below.
            pass

    frame = load_data().copy()
    reach_threshold = float(frame["engagement_rate"].quantile(0.75))
    frame["high_reach"] = (frame["engagement_rate"] >= reach_threshold).astype(int)
    features = ["topic", "day_of_week", "has_media", "followers_count"]
    preprocessor = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), ["topic", "day_of_week", "has_media"])],
        remainder="passthrough",
    )
    model = Pipeline(
        [("prepare", preprocessor), ("classifier", RandomForestClassifier(
            n_estimators=120, min_samples_leaf=8, random_state=42, n_jobs=-1
        ))]
    )
    model.fit(frame[features], frame["high_reach"])
    baseline = float(frame["high_reach"].mean())
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "dataset_modified": dataset_modified,
            "model": model,
            "threshold": reach_threshold,
            "baseline": baseline,
        },
        MODEL_FILE,
    )
    return model, reach_threshold, baseline


def recommend_post(topic: str, followers: int, has_media: bool) -> dict[str, object]:
    """Score every weekday and return the highest-probability choice."""
    frame = load_data()
    topic = topic.strip()
    if topic not in set(frame["topic"]):
        raise ValueError("Choose a topic from the available list.")
    followers = max(1, min(int(followers), 100_000_000))
    model, threshold, baseline = reach_model()
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    choices = pd.DataFrame({
        "topic": [topic] * len(days), "day_of_week": days,
        "has_media": [has_media] * len(days), "followers_count": [followers] * len(days),
    })
    probabilities = model.predict_proba(choices)[:, 1]
    best_index = int(probabilities.argmax())
    return {
        "topic": topic,
        "recommended_day": days[best_index],
        "probability": round(float(probabilities[best_index]) * 100, 1),
        "all_days": [{"day": day, "probability": round(float(probability) * 100, 1)} for day, probability in zip(days, probabilities)],
        "threshold": round(threshold * 100, 2),
        "baseline": round(baseline * 100, 1),
    }


def chart_summary(frame: pd.DataFrame) -> dict[str, str]:
    topic_rates = frame.groupby("topic")["engagement_rate"].mean()
    day_rates = frame.groupby("day_of_week")["engagement_rate"].mean()
    best_topic = topic_rates.idxmax()
    best_day = day_rates.idxmax()
    return {
        "records": f"{len(frame):,}",
        "average_rate": f"{frame['engagement_rate'].mean() * 100:.2f}%",
        "best_topic": f"{best_topic} ({topic_rates[best_topic] * 100:.2f}%)",
        "best_day": f"{best_day} ({day_rates[best_day] * 100:.2f}%)",
        "top_topics": "Top topic: " + best_topic,
        "best_days": "Best day: " + best_day,
        "distribution": f"Median rate: {frame['engagement_rate'].median() * 100:.2f}%",
        "followers": "Each point is one sampled post.",
        "media": "Compare the median line and the spread of both groups.",
        "composition": "Slices show the share of all interactions.",
        "monthly": "Monthly averages reveal changes over time.",
        "heatmap": "Darker cells indicate higher average engagement.",
    }


def make_chart(name: str) -> bytes:
    """Build one well-titled Matplotlib PNG chart in memory."""
    frame = load_data()
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axis = plt.subplots(figsize=(9, 5.1), dpi=130)
    fig.patch.set_facecolor("white")

    if name == "topics":
        values = frame.groupby("topic")["engagement_rate"].mean().sort_values(ascending=True)
        axis.barh(values.index, values.values * 100, color=BLUE)
        axis.set(title="Average Engagement Rate by Content Topic", xlabel="Engagement rate (%)", ylabel="Topic")
    elif name == "days":
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        values = frame.groupby("day_of_week")["engagement_rate"].mean().reindex(order)
        axis.plot(values.index, values.values * 100, marker="o", linewidth=2.5, color=GREEN)
        axis.fill_between(range(len(values)), values.values * 100, color=GREEN, alpha=.13)
        axis.set(title="Average Engagement Rate by Day of Week", xlabel="Posting day", ylabel="Engagement rate (%)")
        axis.tick_params(axis="x", rotation=28)
    elif name == "distribution":
        axis.hist(frame["engagement_rate"] * 100, bins=32, color=PURPLE, edgecolor="white")
        axis.axvline(frame["engagement_rate"].mean() * 100, color=ORANGE, linewidth=2, label="Mean")
        axis.set(title="Distribution of Post Engagement Rates", xlabel="Engagement rate (%)", ylabel="Number of posts")
        axis.legend()
    elif name == "followers":
        sample = frame.sample(min(1800, len(frame)), random_state=42)
        colors = sample["has_media"].map({True: GREEN, False: ORANGE})
        axis.scatter(sample["followers_count"], sample["engagement_rate"] * 100, s=12, c=colors, alpha=.4)
        axis.set(title="Followers vs. Engagement Rate", xlabel="Followers", ylabel="Engagement rate (%)")
        axis.text(.02, .96, "Green = media  |  Orange = no media", transform=axis.transAxes, va="top", fontsize=9)
    elif name == "media":
        groups = [frame.loc[~frame["has_media"], "engagement_rate"] * 100, frame.loc[frame["has_media"], "engagement_rate"] * 100]
        box = axis.boxplot(groups, tick_labels=["No media", "Has media"], patch_artist=True)
        for patch, color in zip(box["boxes"], [ORANGE, GREEN]):
            patch.set_facecolor(color)
            patch.set_alpha(.7)
        axis.set(title="Engagement Rate: Posts With vs. Without Media", xlabel="Post type", ylabel="Engagement rate (%)")
    elif name == "composition":
        values = frame[["likes", "comments", "shares"]].sum()
        axis.pie(values, labels=values.index.str.title(), autopct="%1.1f%%", startangle=90, colors=[BLUE, GREEN, ORANGE], wedgeprops={"edgecolor": "white"})
        axis.set_title("Composition of Total Engagement Actions")
    elif name == "monthly":
        values = frame.groupby("month")["engagement_rate"].mean()
        axis.plot(values.index, values.values * 100, marker="o", color=PURPLE, linewidth=2.5)
        axis.set(title="Average Engagement Rate by Month", xlabel="Month", ylabel="Engagement rate (%)")
        axis.tick_params(axis="x", rotation=35)
    elif name == "heatmap":
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        values = frame.pivot_table(index="day_of_week", columns="topic", values="engagement_rate", aggfunc="mean").reindex(order)
        image = axis.imshow(values.values * 100, cmap="Blues", aspect="auto")
        axis.set(title="Engagement Heatmap: Day of Week × Topic", xlabel="Topic", ylabel="Day")
        axis.set_xticks(range(len(values.columns)), values.columns, rotation=35, ha="right")
        axis.set_yticks(range(len(values.index)), values.index)
        fig.colorbar(image, ax=axis, label="Engagement rate (%)")
    else:
        plt.close(fig)
        raise KeyError(name)

    fig.tight_layout()
    output = io.BytesIO()
    fig.savefig(output, format="png", bbox_inches="tight")
    plt.close(fig)
    return output.getvalue()


def page_html() -> str:
    summary = chart_summary(load_data())
    cards = [
        ("topics", "Topic performance", summary["top_topics"]), ("days", "Best posting days", summary["best_days"]),
        ("distribution", "Rate distribution", summary["distribution"]), ("followers", "Audience-size relationship", summary["followers"]),
        ("media", "Media comparison", summary["media"]), ("composition", "Interaction composition", summary["composition"]),
        ("monthly", "Monthly trend", summary["monthly"]), ("heatmap", "Day-topic heatmap", summary["heatmap"]),
    ]
    chart_cards = "".join(
        f'<article class="chart-card" tabindex="0"><img src="/chart/{key}.png" alt="{escape(title)} chart"><div class="tooltip"><b>{escape(title)}</b><br>{escape(detail)}</div></article>'
        for key, title, detail in cards
    )
    stats = "".join(
        f'<div class="stat"><span>{label}</span><b>{escape(value)}</b></div>'
        for label, value in [("Records analysed", summary["records"]), ("Average engagement", summary["average_rate"]), ("Top topic", summary["best_topic"]), ("Best day", summary["best_day"])]
    )
    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    return template.replace("__SUMMARY_CARDS__", stats).replace("__CHART_CARDS__", chart_cards)


class VisualizerHandler(BaseHTTPRequestHandler):
    def model_page(self) -> str:
        topics = "".join(f'<option value="{escape(topic)}">{escape(topic)}</option>' for topic in sorted(load_data()["topic"].unique()))
        template = (TEMPLATE_DIR / "model.html").read_text(encoding="utf-8")
        return template.replace("__TOPIC_OPTIONS__", topics)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers(); self.wfile.write(page_html().encode())
        elif path == "/model":
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers(); self.wfile.write(self.model_page().encode())
        elif path.startswith("/static/"):
            try:
                file_path = (APP_DIR / path.lstrip("/")).resolve()
                file_path.relative_to(STATIC_DIR.resolve())
                content_type = "text/css; charset=utf-8" if file_path.suffix == ".css" else "application/javascript; charset=utf-8"
                body = file_path.read_bytes()
                self.send_response(200); self.send_header("Content-Type", content_type); self.end_headers(); self.wfile.write(body)
            except (OSError, ValueError):
                self.send_error(404, "Static file not found")
        elif path.startswith("/chart/") and path.endswith(".png"):
            try:
                image = make_chart(path.removeprefix("/chart/").removesuffix(".png"))
                self.send_response(200); self.send_header("Content-Type", "image/png"); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(image)
            except KeyError:
                self.send_error(404, "Chart not found")
        else:
            self.send_error(404, "Page not found")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/recommend":
            self.send_error(404, "Endpoint not found")
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length))
            result = recommend_post(payload["topic"], payload.get("followers", 10_000), bool(payload.get("has_media")))
            body = json.dumps(result).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            self.send_error(400, "Invalid prediction request")


def main() -> None:
    port = int(os.environ.get("PORT", "8050"))
    # 0.0.0.0 accepts Render's public traffic; localhost still works locally.
    server = ThreadingHTTPServer(("0.0.0.0", port), VisualizerHandler)
    print(f"Visualizer running at http://localhost:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()

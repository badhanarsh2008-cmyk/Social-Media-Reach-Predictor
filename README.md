# Social Media Reach Predictor

A beginner-friendly Python web application that analyzes social-media engagement data and recommends the best day to post. It uses Pandas for data preparation, Matplotlib for colorful charts, and a scikit-learn supervised-learning model to estimate high-reach probability.

## Features

- Analyzes 20,000 social-media post records.
- Shows 8 charts: topic bar chart, day line chart, histogram, follower scatter plot, media box plot, engagement pie chart, monthly trend, and day-topic heatmap.
- Lets users select a post topic, follower count, and media choice.
- Compares all seven days and recommends the day with the best high-reach probability.
- Saves the trained model with Joblib and automatically retrains it only if the dataset changes.

## Project Structure

```text
AI Social media engagement predictor/
├── app.py                                  # Python web server, charts, and ML model
├── README.md                               # Project setup and usage guide
├── project_explanation.txt                 # Detailed project explanation
├── data/
│   └── synthetic_social_media_engagement.csv  # Source dataset
├── models/
│   └── reach_model.joblib                  # Saved model, created automatically
├── templates/
│   ├── index.html                          # Visualizer page
│   └── model.html                          # Reach predictor page
└── static/
    ├── css/
    │   └── style.css                       # Page styling
    └── js/
        └── model.js                        # Prediction-page browser logic
```

## Requirements

```powershell
pip install -r requirements.txt
```

## Run Locally

Open a terminal in this project folder and run:

```powershell
python app.py
```

Then open [http://localhost:8050](http://localhost:8050).

Click **Try reach predictor** in the top-right corner to open the supervised-learning prediction page.

## Deploy on Render

Create a **Web Service** from this repository and choose **Python 3**.

| Render setting | Value |
| --- | --- |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app` |

The application automatically uses Render's `PORT` environment variable in
production. Locally, run `python app.py` and open `http://localhost:8050`.

## Saved Model

The first prediction trains a `RandomForestClassifier` and saves it to:

```text
models/reach_model.joblib
```

Future runs load this saved model for faster startup. If `data/synthetic_social_media_engagement.csv` is changed, the application trains and saves a new model automatically.

## Note

The prediction is based on the provided synthetic dataset. It is useful for learning and planning, but it is not a guarantee of real social-media performance.

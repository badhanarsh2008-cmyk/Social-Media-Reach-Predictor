# Social Media Visualizer

This standalone web app cleans the CSV with **Pandas**, creates eight charts with **Matplotlib**, and has a simple **scikit-learn supervised-learning** reach predictor. Hover or focus on a chart card to see a short insight.

Run it from the project folder:

```powershell
python visualizer/app.py
```

Open `http://localhost:8050` in your browser.

The first prediction trains and saves the supervised-learning model in
`models/reach_model.joblib`. Later starts load that saved model automatically.
If the CSV dataset is updated, the app trains and saves a fresh model.

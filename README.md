# 🚕 ml_Google — Chicago Taxi Fare Prediction

My practice work from **[Google's Machine Learning Crash Course (MLCC)](https://developers.google.com/machine-learning/crash-course)**,
built around its Chicago taxi dataset: exploring the data, checking which features
actually predict the fare, and training a linear regression model — now with a
**live fare estimator demo** anyone can try.

## 🎯 Live demo — Taxi Fare Estimator

**Demo:** 🟢 [mlgoogle.vercel.app](https://mlgoogle.vercel.app) (or open `index.html` locally, no build step).

Enter trip distance (miles or km — unit toggle included) and duration (minutes)
and the page estimates the meter fare with a full breakdown of base fare vs.
distance vs. time charges, plus a typical ±$1.13 range from the hold-out MAE.
The estimate renders instantly in JS and is verified against the `/api/fare`
serverless mirror (same coefficients; duplicate checks are skipped and stale
requests aborted).

### The model

```
fare_usd = 3.8413 + 2.0215 × miles + 0.1503 × minutes
```

- **Trained on:** the [MLCC Chicago taxi training set](https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv) — 31,694 usable trips after basic sanity filters (positive miles/seconds/fare, ≤100 miles).
- **Features:** `TRIP_MILES` and trip minutes (`TRIP_SECONDS / 60`) — the two features most strongly correlated with `FARE` in the notebook's correlation matrix.
- **Method:** ordinary least squares linear regression, fit offline by [`train_model.py`](train_model.py) (Python standard library only — no TensorFlow/Keras in the deploy path). Coefficients and metrics live in [`model.json`](model.json).
- **Hold-out evaluation (20% unseen trips):** MAE **$1.13**, RMSE $3.08, R² **0.968**. Adding trip time as a second feature improved MAE from $1.50 (miles only) to $1.13.
- **Limits:** meter fare only (no tips/tolls/extras, matching the `FARE` label); trained on 2022 Chicago trips, so very long or out-of-city trips extrapolate poorly.

Reproduce the training yourself:

```bash
python3 train_model.py            # downloads the MLCC CSV, trains, rewrites model.json
python3 train_model.py my.csv     # or train from a local copy
```

## 📓 The notebook — `prac.ipynb`

Following the MLCC linear-regression exercise, the notebook:

1. Loads the Chicago taxi dataset and keeps `TRIP_MILES`, `TRIP_SECONDS`, `FARE`, `COMPANY`, `PAYMENT_TYPE`, `TIP_RATE`.
2. Explores dataset statistics (max fare $159.25, mean trip 8.29 miles, 31 cab companies, most frequent payment type: Credit Card, no missing values).
3. Builds a correlation matrix and pairplot — `TRIP_MILES` correlates most strongly with `FARE`, `TIP_RATE` the weakest.
4. Defines the MLCC Keras model functions (`create_model` / `train_model`: a single dense node compiled with RMSprop and MSE loss).
5. Two small scikit-learn warm-ups: house size → price, and study hours → exam score.

### How to run it

- **Google Colab (easiest):** upload `prac.ipynb` to [Colab](https://colab.research.google.com/) and run all cells — the first cells install `google-ml-edu`, Keras, TensorFlow, pandas and Plotly, and the dataset is read directly from the MLCC URL.
- **Locally:** `pip install google-ml-edu keras tensorflow pandas numpy matplotlib plotly scikit-learn`, then `jupyter notebook prac.ipynb`.

## 💡 What I learned

- **Start with the data, not the model:** `describe()`, a correlation matrix and a pairplot told me which features were worth using before any training.
- **A linear model is just `y = b + w₁x₁ + w₂x₂`:** the Keras "model" here is literally one dense node learning a weight per feature plus a bias — the same equation the demo page uses.
- **More good features help, measurably:** adding trip duration cut the average fare error from $1.50 to $1.13 on unseen trips.
- **Evaluate on data the model hasn't seen:** hold-out MAE/RMSE/R² is the honest score; training error alone flatters the model.
- **Shipping matters:** a trained model becomes useful when it's a page someone can open — coefficients in `model.json`, plain HTML/CSS/JS, deployable as a static site.

## 🗂️ Files

| File | What it is |
|---|---|
| `index.html` / `styles.css` / `app.js` | Static Taxi Fare Estimator demo (no build step) |
| `model.json` | Trained coefficients, data source and hold-out metrics |
| `train_model.py` | Reproducible OLS training script (stdlib only) |
| `prac.ipynb` | MLCC notebook: EDA, correlation, Keras model functions, sklearn warm-ups |
| `vercel.json` | Static-site config for Vercel |

## 🚀 Deploy

Import this repo into [Vercel](https://vercel.com/new) with framework preset **Other**
and no build command — it's a plain static site.

---

By **Priya Bharti** ([@priya12996](https://github.com/priya12996)) · B.Tech CSE, graduating 2027 · Open to ML / software internships in Delhi NCR.

## Fare API

`POST /api/fare` with JSON `{"miles":5.9,"minutes":18}` returns the fare and breakdown from the same coefficients as `model.json`, with input validation (400/405 JSON errors). The page renders instantly from JS, verifies against the API, and labels the estimate local-only if the API is unreachable.

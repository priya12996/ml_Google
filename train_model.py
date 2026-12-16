#!/usr/bin/env python3
"""Train the Chicago taxi fare model used by the static demo.

Standard library only -- no TensorFlow/Keras/scikit-learn needed, so this
runs anywhere and stays out of the Vercel deploy path.

Usage:
    python3 train_model.py                 # download the MLCC CSV, train, write model.json
    python3 train_model.py path/to.csv     # train from a local copy instead

Data: Google ML Crash Course Chicago taxi training set
      https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv
Model: FARE ~ intercept + w1*TRIP_MILES + w2*(TRIP_SECONDS/60), fit by OLS.
"""
import csv
import io
import json
import math
import random
import sys
import urllib.request

DATA_URL = "https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv"


def load_rows(source):
    if source:
        text = open(source, newline="", encoding="utf-8").read()
    else:
        print(f"Downloading {DATA_URL} ...")
        with urllib.request.urlopen(DATA_URL, timeout=60) as resp:
            text = resp.read().decode("utf-8")
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        try:
            miles = float(r["TRIP_MILES"])
            seconds = float(r["TRIP_SECONDS"])
            fare = float(r["FARE"])
        except (KeyError, TypeError, ValueError):
            continue
        if miles > 0 and seconds > 0 and fare > 0 and miles <= 100 and seconds <= 86400 and fare <= 500:
            rows.append((miles, seconds / 60.0, fare))
    return rows


def ols(data):
    """Least squares for y ~ b + w1*x1 + w2*x2 via normal equations."""
    n = 3
    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for miles, minutes, fare in data:
        x = [1.0, miles, minutes]
        for i in range(n):
            b[i] += x[i] * fare
            for j in range(n):
                a[i][j] += x[i] * x[j]
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[pivot] = m[pivot], m[i]
        for r in range(n):
            if r != i:
                factor = m[r][i] / m[i][i]
                for c in range(i, n + 1):
                    m[r][c] -= factor * m[i][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def metrics(data, coef):
    ys = [r[2] for r in data]
    mean = sum(ys) / len(ys)
    abs_err = sq_err = ss_tot = 0.0
    for miles, minutes, fare in data:
        pred = coef[0] + coef[1] * miles + coef[2] * minutes
        abs_err += abs(pred - fare)
        sq_err += (pred - fare) ** 2
        ss_tot += (fare - mean) ** 2
    return {
        "mae_usd": round(abs_err / len(data), 4),
        "rmse_usd": round(math.sqrt(sq_err / len(data)), 4),
        "r2": round(1 - sq_err / ss_tot, 4),
    }


def main():
    rows = load_rows(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Usable rows: {len(rows)}")
    shuffled = rows[:]
    random.Random(42).shuffle(shuffled)
    cut = int(len(shuffled) * 0.8)
    holdout_coef = ols(shuffled[:cut])
    holdout = metrics(shuffled[cut:], holdout_coef)
    print("Hold-out (20%) metrics:", holdout)
    coef = ols(rows)
    print(f"Final model (all rows): fare = {coef[0]:.4f} + {coef[1]:.4f}*miles + {coef[2]:.4f}*minutes")
    out = {
        "model": "ordinary least squares linear regression",
        "label": "FARE (USD)",
        "features": ["TRIP_MILES", "TRIP_MINUTES (= TRIP_SECONDS / 60)"],
        "formula": f"fare_usd = {coef[0]:.4f} + {coef[1]:.4f} * miles + {coef[2]:.4f} * minutes",
        "coefficients": {
            "intercept_usd": round(coef[0], 4),
            "per_mile_usd": round(coef[1], 4),
            "per_minute_usd": round(coef[2], 4),
        },
        "training_data": {
            "source": "Google ML Crash Course Chicago taxi training set",
            "url": DATA_URL,
            "rows_used": len(rows),
            "filters": "miles>0, seconds>0, fare>0, miles<=100, seconds<=86400, fare<=500",
        },
        "holdout_evaluation": {"split": "80/20, shuffled with seed 42", **{
            "test_" + k: v for k, v in holdout.items()}},
        "note": "Excludes tips, tolls and extras. Reproduce with: python3 train_model.py",
    }
    with open("model.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print("Wrote model.json")


if __name__ == "__main__":
    main()

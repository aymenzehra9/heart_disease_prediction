from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DATASET_PATH = BASE_DIR / "dataset" / "heart_disease_dataset.csv"
METRICS_PATH = MODEL_DIR / "metrics.json"
LOGISTIC_MODEL_PATH = MODEL_DIR / "logistic_model.pkl"
SVM_MODEL_PATH = MODEL_DIR / "svm_model.pkl"

app = Flask(__name__)


def ensure_trained_models() -> None:
    missing_files = [
        path
        for path in [METRICS_PATH, LOGISTIC_MODEL_PATH, SVM_MODEL_PATH]
        if not path.exists()
    ]
    if missing_files:
        subprocess.run([sys.executable, "train_model.py"], cwd=BASE_DIR, check=True)


def load_metrics() -> dict:
    ensure_trained_models()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_dataset() -> pd.DataFrame:
    ensure_trained_models()
    return pd.read_csv(DATASET_PATH)


def get_model(model_choice: str):
    ensure_trained_models()
    if model_choice == "svm":
        return joblib.load(SVM_MODEL_PATH), "Support Vector Machine"
    return joblib.load(LOGISTIC_MODEL_PATH), "Logistic Regression"


@app.route("/")
def home():
    return render_template("home.html", metrics=load_metrics(), active_page="home")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    metrics = load_metrics()
    result = None
    selected_model = "logistic"

    if request.method == "POST":
        selected_model = request.form.get("model", "logistic")
        age = int(request.form["age"])
        blood_pressure = int(request.form["blood_pressure"])
        cholesterol = int(request.form["cholesterol"])

        model, model_name = get_model(selected_model)
        input_data = pd.DataFrame(
            [[age, blood_pressure, cholesterol]],
            columns=["age", "blood_pressure", "cholesterol"],
        )
        prediction = int(model.predict(input_data)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(input_data)[0][1])

        result = {
            "risk": prediction == 1,
            "model_name": model_name,
            "probability": probability,
            "age": age,
            "blood_pressure": blood_pressure,
            "cholesterol": cholesterol,
        }

    return render_template(
        "predict.html",
        metrics=metrics,
        result=result,
        selected_model=selected_model,
        active_page="predict",
    )


@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        metrics=load_metrics(),
        active_page="dashboard",
    )


@app.route("/dataset")
def dataset():
    metrics = load_metrics()
    df = load_dataset()
    target_counts = df["heart_disease"].value_counts().to_dict()

    return render_template(
        "dataset.html",
        metrics=metrics,
        preview_rows=df.head(12).to_dict(orient="records"),
        risk_count=int(target_counts.get(1, 0)),
        no_risk_count=int(target_counts.get(0, 0)),
        active_page="dataset",
    )


@app.route("/about")
def about():
    return render_template("about.html", metrics=load_metrics(), active_page="about")


if __name__ == "__main__":
    app.run(debug=True)

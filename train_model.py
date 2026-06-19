from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
STATIC_DIR = BASE_DIR / "static"
DATASET_PATH = DATASET_DIR / "heart_disease_dataset.csv"
METRICS_PATH = MODEL_DIR / "metrics.json"
LOGISTIC_MODEL_PATH = MODEL_DIR / "logistic_model.pkl"
SVM_MODEL_PATH = MODEL_DIR / "svm_model.pkl"


def ensure_dirs() -> None:
    DATASET_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    STATIC_DIR.mkdir(exist_ok=True)


def create_dataset(rows: int = 700, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(25, 81, rows)
    blood_pressure = np.clip(rng.normal(122 + (age - 45) * 0.45, 15, rows), 85, 205)
    cholesterol = np.clip(rng.normal(190 + (age - 45) * 0.9, 35, rows), 120, 360)

    risk_score = (
        -8.5
        + 0.075 * age
        + 0.028 * blood_pressure
        + 0.018 * cholesterol
        + rng.normal(0, 0.9, rows)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    heart_disease = (probability >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "blood_pressure": blood_pressure.round().astype(int),
            "cholesterol": cholesterol.round().astype(int),
            "heart_disease": heart_disease,
        }
    )


def load_or_create_dataset() -> pd.DataFrame:
    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)

    df = create_dataset()
    df.to_csv(DATASET_PATH, index=False)
    return df


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, training_time: float) -> dict:
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)

    return {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "training_time": round(training_time, 4),
        "confusion_matrix": matrix.tolist(),
    }


def save_metric_chart(metrics: list[dict]) -> None:
    chart_df = pd.DataFrame(metrics)
    chart_df = chart_df.melt(
        id_vars="name",
        value_vars=["accuracy", "precision", "recall", "f1_score"],
        var_name="Metric",
        value_name="Score",
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(data=chart_df, x="Metric", y="Score", hue="name", palette=["#2364aa", "#f26a4f"])
    plt.ylim(0, 1)
    plt.xlabel("")
    plt.ylabel("Score")
    plt.title("Model Performance Comparison")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "metrics_comparison.png", dpi=160)
    plt.close()


def save_confusion_matrices(metrics: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(metrics), figsize=(10, 4))

    for axis, metric in zip(axes, metrics):
        sns.heatmap(
            metric["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No Risk", "Risk"],
            yticklabels=["No Risk", "Risk"],
            ax=axis,
        )
        axis.set_title(metric["name"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(STATIC_DIR / "confusion_matrices.png", dpi=160)
    plt.close()


def train() -> None:
    ensure_dirs()
    df = load_or_create_dataset()
    df = df.dropna()

    x = df[["age", "blood_pressure", "cholesterol"]]
    y = df["heart_disease"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", random_state=42)),
            ]
        ),
    }

    trained_metrics = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - start
        trained_metrics.append(evaluate_model(name, model, x_test, y_test, training_time))

        if name == "Logistic Regression":
            joblib.dump(model, LOGISTIC_MODEL_PATH)
        else:
            joblib.dump(model, SVM_MODEL_PATH)

    save_metric_chart(trained_metrics)
    save_confusion_matrices(trained_metrics)

    summary = {
        "dataset_rows": int(len(df)),
        "features": ["age", "blood_pressure", "cholesterol"],
        "target": "heart_disease",
        "metrics": trained_metrics,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Training complete")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Models: {MODEL_DIR}")
    print(f"Metrics: {METRICS_PATH}")


if __name__ == "__main__":
    train()

# Heart Disease Prediction Web Application

Flask machine learning project that predicts heart disease risk from patient age, blood pressure, and cholesterol.

## Features

- Multi-page Flask web application
- Professional navigation with icons
- Flask web form for user input
- Logistic Regression model
- Support Vector Machine model
- Accuracy, precision, recall, F1 score, confusion matrix, and training time comparison
- Auto-generated dataset with 700 records
- Dashboard charts generated with Matplotlib and Seaborn

## Project Structure

```text
Heart_Disease_Project/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── dataset/
│   └── heart_disease_dataset.csv
├── model/
│   ├── logistic_model.pkl
│   ├── svm_model.pkl
│   └── metrics.json
├── static/
│   ├── style.css
│   ├── metrics_comparison.png
│   └── confusion_matrices.png
└── templates/
    ├── base.html
    ├── home.html
    ├── predict.html
    ├── dashboard.html
    ├── dataset.html
    └── about.html
```

## Run Locally

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Pages:

- `/` Home
- `/predict` Prediction form
- `/dashboard` Model comparison dashboard
- `/dataset` Dataset preview
- `/about` Project documentation

## Deployment Note

Vercel is not ideal for a full Flask machine learning app because it runs Python as serverless functions. For this Flask project, Render, Railway, or PythonAnywhere are better choices.

For Render:

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`

Add this to `requirements.txt` before deploying on Render:

```text
gunicorn
```

## Report Sections

1. Introduction
2. Problem Statement
3. Dataset Description
4. Data Preprocessing
5. Feature Engineering
6. Algorithms Used
7. Model Training Process
8. Evaluation Metrics
9. Comparison Analysis
10. Conclusion and Future Work

# MedGuardAI — Explainable Health-Risk Demo

MedGuardAI is a small Streamlit demonstration of a binary classification workflow using a Logistic Regression model and feature coefficients as a basic explainability view.

> **Medical safety note:** The repository currently contains only **five sample rows**. This is not a clinically validated model. Its predictions and probabilities are not medically reliable and must not be used for diagnosis, treatment, screening, or health decisions.

## What the demo does

- Loads the local **heart.csv** file.
- Uses age, cholesterol, blood pressure, and smoking as input features.
- Standardizes numeric inputs and fits a class-balanced Logistic Regression classifier.
- Lets a user enter sample values and view the predicted class and model score.
- Displays the fitted classifier coefficients as a simple feature-weight view.

## Tech stack

- Python
- Streamlit
- pandas
- scikit-learn

## Run locally

    git clone https://github.com/SAMEERSHARMA2804/MedGuardAI.git
    cd MedGuardAI
    python -m venv .venv

Activate the environment:

**Windows PowerShell**
    .venv\Scripts\Activate.ps1

**macOS / Linux**
    source .venv/bin/activate

Install and launch:

    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Dataset format

The CSV is expected to contain the columns **age**, **cholesterol**, **blood_pressure**, **smoking**, and **disease**. The target must contain both binary classes.

## Important limitations

- Five observations are far too few to train or evaluate a meaningful medical prediction model.
- There is no independent train/test evaluation or clinical validation in the current app.
- Coefficients show model weights, not causal effects or medical importance.
- A real health application would require representative, consented data, rigorous validation, bias analysis, privacy controls, clinical oversight, and regulatory review.

## Quality checks

[![Python CI](https://github.com/SAMEERSHARMA2804/MedGuardAI/actions/workflows/ci.yml/badge.svg)](https://github.com/SAMEERSHARMA2804/MedGuardAI/actions/workflows/ci.yml)

Run the dataset integrity test with `pip install -r requirements.txt pytest` followed by `pytest -q`. This only checks the tiny demo dataset's structure. It does not provide clinical validation, and the app must not be used for diagnosis or treatment decisions.

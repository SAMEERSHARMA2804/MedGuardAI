from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="MedGuardAI", page_icon="🩺", layout="centered")
st.title("🩺 MedGuardAI — Health Risk Demo")
st.write("An educational machine-learning demonstration with a transparent feature-contribution view.")

DATA_PATH = Path(__file__).resolve().parent / "heart.csv"

@st.cache_resource
def load_demo_model():
    data = pd.read_csv(DATA_PATH)
    target = "disease"
    if target not in data.columns or len(data) < 4:
        raise ValueError("heart.csv must contain at least four rows and a disease target column.")
    features = [column for column in data.columns if column != target]
    if not features or data[target].nunique() != 2:
        raise ValueError("The dataset must contain input features and both target classes.")
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(data[features], data[target].astype(int))
    return data, features, model

try:
    df, features, model = load_demo_model()
except Exception as exc:
    st.error("The demo model could not be loaded.")
    st.caption(str(exc))
    st.stop()

st.warning(f"The repository currently contains only {len(df)} sample records. This is a software demonstration, not a clinically validated model; its predictions and probabilities are not medically reliable.")
st.subheader("Sample training data")
st.dataframe(df, use_container_width=True)

st.subheader("Risk estimate demo")
with st.form("risk_form"):
    values = {}
    for feature in features:
        series = pd.to_numeric(df[feature], errors="coerce").dropna()
        default = float(series.median()) if not series.empty else 0.0
        minimum = float(series.min()) if not series.empty else 0.0
        maximum = float(series.max()) if not series.empty else max(default + 1, 1.0)
        if feature.lower() in {"smoking", "smoker"}:
            values[feature] = st.selectbox(feature.replace("_", " ").title(), [0, 1], format_func=lambda x: "Yes" if x else "No")
        else:
            values[feature] = st.number_input(feature.replace("_", " ").title(), value=default, min_value=min(0.0, minimum), max_value=max(maximum * 2, default + 1))
    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    input_df = pd.DataFrame([values], columns=features)
    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][list(model.classes_).index(1)])
    st.metric("Demo model class", "Higher risk" if prediction == 1 else "Lower risk", f"Model score: {probability:.1%}")
    st.caption("This output is generated from a tiny synthetic/sample dataset. It must not be used for diagnosis, treatment, or medical decisions.")

st.subheader("Model feature weights (explainability demo)")
weights = pd.DataFrame({"Feature": features, "Coefficient": model.named_steps["classifier"].coef_[0]})
weights["Absolute impact"] = weights["Coefficient"].abs()
st.dataframe(weights.sort_values("Absolute impact", ascending=False), hide_index=True, use_container_width=True)

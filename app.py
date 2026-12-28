from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
MODEL_FALLBACK_PATHS = (
    BASE_DIR / "house_price_prediction_model.joblib",
)
EXPECTED_FEATURES = ["Area", "Bedrooms", "Age"]

st.set_page_config(
    page_title="Property Value Estimator",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading model artifact...")
def load_model(path: Path):
    model_path = next(
        (candidate for candidate in (path, *MODEL_FALLBACK_PATHS) if candidate.exists()),
        None,
    )
    if model_path is None:
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. "
            "Ensure 'models/model.pkl' is committed to the repository."
        )
    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise TypeError("Loaded artifact does not implement a .predict() method.")
    return model


def validate_features(model) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return EXPECTED_FEATURES


def prepare_batch_df(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required columns: {missing}")
    X = df[features].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError(
            "Batch input contains non-numeric or missing values in required feature columns."
        )
    return X


st.title("Property Value Estimator")
st.caption("Production inference UI for a scikit-learn LinearRegression model")

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load model: {exc}")
    st.stop()

features = validate_features(model)
trained_version = getattr(model, "_sklearn_version", "unknown")

if trained_version != "unknown" and sklearn.__version__ != trained_version:
    st.warning(
        f"Runtime scikit-learn ({sklearn.__version__}) differs from model "
        f"training version ({trained_version}). Verify predictions before production use."
    )

with st.sidebar:
    st.header("Model Metadata")
    st.write(f"**Estimator:** `{type(model).__name__}`")
    st.write(f"**Features:** `{', '.join(features)}`")
    st.write(f"**Saved sklearn version:** `{trained_version}`")
    st.write(f"**Runtime sklearn version:** `{sklearn.__version__}`")

tab_single, tab_batch, tab_inspect = st.tabs(
    ["Single Prediction", "Batch CSV Scoring", "Model Inspector"]
)

with tab_single:
    st.subheader("Single Property Input")
    col1, col2, col3 = st.columns(3)
    with col1:
        area = st.number_input("Area", min_value=0.0, value=1800.0, step=50.0)
    with col2:
        bedrooms = st.number_input("Bedrooms", min_value=0, value=3, step=1)
    with col3:
        age = st.number_input("Age", min_value=0.0, value=10.0, step=1.0)

    if st.button("Predict", type="primary"):
        input_df = pd.DataFrame(
            [[area, bedrooms, age]],
            columns=features,
        )
        prediction = float(model.predict(input_df)[0])
        st.metric(label="Predicted Output", value=f"{prediction:,.4f}")

with tab_batch:
    st.subheader("Batch Scoring via CSV")
    st.write(f"Required columns: `{', '.join(features)}`")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            X_batch = prepare_batch_df(raw_df, features)
            preds = model.predict(X_batch)

            result_df = raw_df.copy()
            result_df["prediction"] = preds

            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                label="Download Predictions CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")

with tab_inspect:
    st.subheader("Learned Parameters")
    if hasattr(model, "intercept_"):
        st.write(f"**Intercept:** `{np.asarray(model.intercept_).item():.6f}`")
    if hasattr(model, "coef_"):
        coef_df = pd.DataFrame(
            {
                "feature": features,
                "coefficient": np.asarray(model.coef_).ravel(),
            }
        )
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
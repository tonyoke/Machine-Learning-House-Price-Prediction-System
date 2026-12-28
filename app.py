from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
MODEL_FALLBACK_PATHS = (BASE_DIR / "house_price_prediction_model.joblib",)
PROFILE_PATH = BASE_DIR / "okezie-profile.jpg"
EXPECTED_FEATURES = ["Area", "Bedrooms", "Age"]

st.set_page_config(
    page_title="Okezie | Property Value Estimator",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root,
    .stApp {
        --text-color: #17283e !important;
        --background-color: #f3f6fa !important;
        --secondary-background-color: #eaf0f6 !important;
        --primary-color: #168b78 !important;
        background:
            radial-gradient(ellipse at 75% 0%, rgba(210, 230, 235, 0.45), transparent 38%),
            linear-gradient(145deg, #f8fafc 0%, #eef3f8 100%);
        color: #17283e;
    }
    [data-testid="stHeader"],
    [data-testid="stToolbar"] {
        background: rgba(243, 246, 250, 0.92) !important;
    }
    [data-testid="stSidebar"] {
        background: #10233f;
        border-right: 1px solid #1e385b;
    }
    [data-testid="stSidebar"] * {
        color: #edf4fb !important;
    }
    [data-testid="stSidebar"] code {
        color: #b7e5d9 !important;
        background: rgba(255, 255, 255, 0.1);
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stImage"] img {
        border-radius: 50%;
        border: 3px solid #59c4a8;
        object-fit: cover;
    }
    .eyebrow {
        color: #168b78;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .hero-copy {
        color: #5e7086;
        font-size: 1.05rem;
        margin-top: -0.5rem;
    }
    .result-card {
        background: linear-gradient(120deg, #123c49, #173b50);
        border: 1px solid #286979;
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 12px 30px rgba(27, 57, 78, 0.12);
    }
    .result-label {
        color: #a7e4d7;
        font-size: 0.88rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .result-value {
        color: #f2fffc;
        font-size: 2.2rem;
        font-weight: 750;
        line-height: 1.25;
    }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #dce5ee;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 5px 16px rgba(23, 40, 62, 0.04);
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #17283e !important;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stTab"] {
        color: #53677e !important;
    }
    [data-testid="stTab"] * {
        color: inherit !important;
    }
    [data-testid="stTab"][aria-selected="true"] {
        color: #147d6d !important;
    }
    [data-testid="stTab"] .react-aria-SelectionIndicator {
        background-color: #168b78 !important;
    }
    [data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #168b78 !important;
        color: #ffffff !important;
    }
    [data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.94);
        border: 1px solid #dce5ee;
        border-radius: 14px;
        padding: 1.25rem;
        box-shadow: 0 8px 24px rgba(23, 40, 62, 0.05);
    }
    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button {
        background: #168b78;
        border: 0;
        color: #ffffff;
        font-weight: 700;
    }
    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
        background: #116f61;
        color: #ffffff;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [role="combobox"] {
        background: #ffffff;
        color: #17283e;
        border-color: #cbd7e3;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading valuation model...")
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
    values = df[features].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise ValueError(
            "Batch input contains non-numeric or missing values in required feature columns."
        )
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Batch input contains infinite values in required feature columns.")
    return values


def feature_default(feature: str) -> tuple[float | int, float | int]:
    name = feature.lower()
    if "bedroom" in name:
        return 3, 1
    if "age" in name:
        return 10.0, 1.0
    if "area" in name:
        return 1800.0, 50.0
    return 0.0, 1.0


try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.title("Property Value Estimator")
    st.error(f"Failed to load model: {exc}")
    st.stop()

features = validate_features(model)
trained_version = getattr(model, "_sklearn_version", "unknown")

with st.sidebar:
    if PROFILE_PATH.exists():
        st.image(str(PROFILE_PATH), width=112)
    st.subheader("Okezie")
    st.caption("Property intelligence")
    st.divider()
    st.markdown("**Valuation model**")
    st.write(f"Estimator: `{type(model).__name__}`")
    st.write(f"Inputs: `{len(features)}` property details")
    st.write(f"scikit-learn: `{sklearn.__version__}`")
    st.caption("Estimates are model outputs, not certified appraisals.")

st.markdown(
    '<div class="eyebrow">Okezie · Property intelligence</div>',
    unsafe_allow_html=True,
)
st.title("Property Value Estimator")
st.markdown(
    '<p class="hero-copy">A clearer way to explore a property estimate. Enter the property details '
    "or upload a spreadsheet to score multiple properties.</p>",
    unsafe_allow_html=True,
)

if trained_version != "unknown" and sklearn.__version__ != trained_version:
    st.warning(
        f"Runtime scikit-learn ({sklearn.__version__}) differs from model "
        f"training version ({trained_version}). Verify predictions before production use."
    )

overview = st.columns(3)
overview[0].metric("Model", type(model).__name__)
overview[1].metric("Property inputs", len(features))
overview[2].metric("Scoring mode", "Interactive")

estimate_tab, batch_tab, model_tab = st.tabs(
    ["Estimate a property", "Score a CSV", "Model details"]
)

with estimate_tab:
    st.subheader("Property details")
    st.caption("Enter values using the same measurement units as the model's training data.")
    with st.form("property_estimate_form"):
        columns = st.columns(min(3, max(1, len(features))))
        input_values = {}
        for index, feature in enumerate(features):
            default, step = feature_default(feature)
            with columns[index % len(columns)]:
                input_values[feature] = st.number_input(
                    feature,
                    min_value=0 if isinstance(default, int) else 0.0,
                    value=default,
                    step=step,
                    key=f"property_{feature}",
                    help=f"Use the {feature} units expected by the model.",
                )
        submitted = st.form_submit_button(
            "Estimate property value",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            input_df = pd.DataFrame([input_values], columns=features)
            prediction = float(model.predict(input_df)[0])
            if not np.isfinite(prediction):
                raise ValueError("The model returned a non-finite estimate.")
            st.session_state["latest_estimate"] = prediction
            history = st.session_state.setdefault("estimate_history", [])
            history.insert(0, {"Property inputs": input_values.copy(), "Estimate": prediction})
            del history[10:]
        except (TypeError, ValueError) as exc:
            st.error(f"Could not estimate this property: {exc}")

    if "latest_estimate" in st.session_state:
        prediction = st.session_state["latest_estimate"]
        st.markdown(
            f'<div class="result-card"><div class="result-label">Estimated value · model output</div>'
            f'<div class="result-value">{prediction:,.2f}</div></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "The output unit and accuracy depend on the data used to train this model. "
            "Use this estimate as an informational starting point."
        )

    history = st.session_state.get("estimate_history", [])
    if history:
        with st.expander("Recent estimates", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Estimate": f"{item['Estimate']:,.2f}",
                            **item["Property inputs"],
                        }
                        for item in history
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            if st.button("Clear estimate history"):
                del st.session_state["estimate_history"]
                st.session_state.pop("latest_estimate", None)
                st.rerun()

with batch_tab:
    st.subheader("Score multiple properties")
    st.write(f"Your CSV must include: **{', '.join(features)}**")
    template = pd.DataFrame(
        [{feature: feature_default(feature)[0] for feature in features}]
    ).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV template",
        data=template,
        file_name="property-input-template.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Upload property data", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            batch_features = prepare_batch_df(raw_df, features)
            predictions = np.asarray(model.predict(batch_features)).reshape(-1)
            if len(predictions) != len(raw_df) or not np.isfinite(predictions).all():
                raise ValueError("The model returned invalid results for this CSV.")
            result_df = raw_df.copy()
            result_df["Estimated value"] = predictions
            st.success(f"Scored {len(result_df):,} properties.")
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download estimates",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="property-estimates.csv",
                mime="text/csv",
                type="primary",
            )
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(f"CSV scoring failed: {exc}")

with model_tab:
    st.subheader("About this model")
    st.write(
        "This app uses a trained scikit-learn model to estimate property values from "
        "the inputs listed below. Estimates are informational and should not replace "
        "a professional valuation."
    )
    st.write(f"**Estimator:** `{type(model).__name__}`")
    st.write(f"**Features:** {', '.join(features)}")
    st.write(f"**Training scikit-learn version:** `{trained_version}`")
    if hasattr(model, "intercept_"):
        st.metric("Model intercept", f"{np.asarray(model.intercept_).item():,.4f}")
    if hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_).ravel()
        if len(coefficients) == len(features):
            st.markdown("**Feature coefficients**")
            st.dataframe(
                pd.DataFrame(
                    {"Property input": features, "Coefficient": coefficients}
                ),
                use_container_width=True,
                hide_index=True,
            )

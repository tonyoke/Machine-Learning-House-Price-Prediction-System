# Okezie's Property Value Estimator

A personalized Streamlit interface for estimating property values with a trained
scikit-learn model. The dashboard supports interactive single-property estimates,
CSV batch scoring, downloadable templates and results, recent estimate history,
and model details. Okezie's profile photo appears in the sidebar.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Model and input data

The app loads `models/model.pkl` and derives required input columns from the
model when available. For CSV scoring, include those columns with numeric values.
Use the provided CSV template to get started. Enter values in the same units used
to train the model; the result's units and accuracy depend on that training data.

## Repository structure

```text
.
├── app.py
├── models/
│   └── model.pkl
├── okezie-profile.jpg
├── readme.md
└── requirements.txt
```

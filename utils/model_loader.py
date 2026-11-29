"""
Model Loader Utility
Safely loads the trained machine learning pipeline from model/noshow_model.pkl
Cross-platform compatible (Windows, macOS, Linux / Streamlit Community Cloud)
"""

import os
import joblib
import streamlit as st

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POSSIBLE_PATHS = [
    os.path.join(BASE_DIR, "model", "noshow_model.pkl"),
    os.path.join("model", "noshow_model.pkl"),
    os.path.join(BASE_DIR, "model", "logistic_regression_model.joblib"),
    os.path.join("model", "logistic_regression_model.joblib"),
    os.path.join(BASE_DIR, "noshow_model.pkl"),
    "noshow_model.pkl"
]


@st.cache_resource(show_spinner="Loading trained ML model...")
def load_trained_model():
    """
    Loads and returns the pre-trained Scikit-Learn pipeline.
    Uses st.cache_resource to cache the loaded model across user interactions.
    """
    loaded_model = None
    resolved_path = None

    for path in POSSIBLE_PATHS:
        normalized_path = os.path.normpath(path)
        if os.path.exists(normalized_path):
            try:
                loaded_model = joblib.load(normalized_path)
                resolved_path = normalized_path
                break
            except Exception:
                continue

    if loaded_model is None:
        raise FileNotFoundError(
            "Could not find or load 'noshow_model.pkl'. Please ensure the model file is placed in the 'model/' directory."
        )

    return loaded_model, resolved_path


def get_model_summary(pipeline):
    """
    Extracts transparent pipeline configuration details without guessing or inventing metrics.
    """
    info = {
        "pipeline_type": type(pipeline).__name__,
        "expected_features": list(getattr(pipeline, "feature_names_in_", [])),
        "steps": [step_name for step_name, _ in pipeline.steps] if hasattr(pipeline, "steps") else [],
        "classes": list(getattr(pipeline, "classes_", []))
    }
    
    # Preprocessor info
    if hasattr(pipeline, "named_steps") and "preprocessing" in pipeline.named_steps:
        prep = pipeline.named_steps["preprocessing"]
        info["transformers"] = [t[0] for t in getattr(prep, "transformers", [])]

    # Classifier info
    if hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps:
        clf = pipeline.named_steps["classifier"]
        info["classifier_type"] = type(clf).__name__
        if hasattr(clf, "get_params"):
            params = clf.get_params()
            info["classifier_params"] = {k: params[k] for k in ["class_weight", "C", "solver", "max_iter"] if k in params}

    return info

""" from models.model_loader import registry
from pipeline.preprocessing import clean_text
from pipeline.features_extractor import FeatureExtractor """
from backend.models.model_loader import registry
from backend.pipeline.preprocessing import clean_text
from backend.pipeline.features_extractor import FeatureExtractor
import joblib
import pandas as pd
from pathlib import Path
import numpy as np
import json


# ── Label maps ────────────────────────────────────────────────────────────────
BINARY_LABEL_MAP  = {0: "Human", 1: "AI"}
MODEL_LABEL_MAP  = {0: "deepseek", 1: "gpt_oss", 2: "llama", 3: "mistral7b", 4: "mistral_nemo"}


BASE_DIR = Path(__file__).parent.parent

REFERENCE_MODELS_BINARY = (BASE_DIR / "models" / "models" / "ml" / "binary" / "reference_models_binary_final.joblib")
REFERENCE_MODELS_MULTICLASS = (BASE_DIR / "models" / "models" / "ml" / "multiclass" / "reference_models_ai.joblib")


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def predict_text(text, model_name, model_type):
    if model_name == "binary/model":
        return predict_binary_then_model(text, model_type)

    elif model_name == "binary":
        label, prob_ai, prob_human, gen_model,features = predict_binary(text, model_name, model_type)
        return {"label": label, "probai": prob_ai, "probhuman":prob_human ,"probmodel":None, "gen_model": gen_model,"features":features}

    elif model_name == "model":
        label, probai, probhuman, probmodel,features = predict_model(text, model_name, model_type)
        return {"label": 1, "probai":probai, "probhuman":probhuman, "probmodel":probmodel, "gen_model": label,"features":features}


# ── Confidence helpers ────────────────────────────────────────────────────

def _confidence_binary(self, model, df_row: pd.DataFrame) -> float:
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return float(max(model.predict_proba(df_row)[0]))
    elif hasattr(clf, "decision_function"):
        score = model.decision_function(df_row)[0]
        return float(1 / (1 + np.exp(-abs(score))))
    return 0.0

def _confidence_multiclass(model, X: pd.DataFrame) -> float:
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return float(max(model.predict_proba(X)[0]))
    elif hasattr(clf, "decision_function"):
        scores  = model.decision_function(X)[0]
        exp_s   = np.exp(scores - np.max(scores))
        softmax = exp_s / exp_s.sum()
        return float(max(softmax))
    return 0.0

# ══════════════════════════════════════════════════════════════════════════════
# BINARY PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def _proba_binary(model, df_row: pd.DataFrame) -> tuple[float, float]:
        clf = model.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            proba = model.predict_proba(df_row)[0]
            return float(proba[0]), float(proba[1])  # (prob_human, prob_ai)
        elif hasattr(clf, "decision_function"):
            score = model.decision_function(df_row)[0]
            prob_ai = float(1 / (1 + np.exp(-score)))
            return 1 - prob_ai, prob_ai
        return 0.0, 0.0

def predict_binary(text, model_name, model_type,
                   reference_models_path=REFERENCE_MODELS_BINARY):

    if model_type == "dl":
        # ── DL path: use registry.predict_dl() which handles all three variants ──
        result = registry.predict_dl(text, model_name)
        label  = BINARY_LABEL_MAP[result["label"]]
        return label, result["probability"], "Binary"

    # ── ML path ────────────────────────────────────────────────────────────────
    if model_name not in registry.ml_models:
        raise KeyError(f"ML model '{model_name}' not loaded in registry.")

    model = registry.ml_models[model_name]

    reference_models = joblib.load(reference_models_path)
    extractor        = FeatureExtractor(reference_models=reference_models)
    features         = extractor.extract(text)
    df_row           = pd.DataFrame([features])

    pred  = model.predict(df_row)[0]
    label = pred
    #label = BINARY_LABEL_MAP.get(pred, "Unknown")

    prob_human, prob_ai = _proba_binary(model, df_row)
    #print(f"Prediction: {pred} ({label})")
    #print(f"P(Human): {prob_human:.4f}  P(AI): {prob_ai:.4f}")

    #confidence = _sklearn_confidence(model, df_row)
    return label, prob_ai, prob_human, "Binary", features


# ══════════════════════════════════════════════════════════════════════════════
# MODEL DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def predict_model(text, model_name, model_type,
                  reference_models_path=REFERENCE_MODELS_MULTICLASS):

    if model_type == "dl":
        # Placeholder — add a DL model-detection model here when available
        raise NotImplementedError("DL model-detection not yet implemented.")

    # ── ML path ────────────────────────────────────────────────────────────────
    if model_name not in registry.ml_models:
        raise KeyError(f"ML model '{model_name}' not loaded in registry.")

    model = registry.ml_models[model_name]

    reference_models = joblib.load(reference_models_path)
    extractor        = FeatureExtractor(reference_models=reference_models)
    with open(BASE_DIR / "models" / "models" / "ml" / "multiclass" /"feature_order.json") as f:
        model_feature_order = json.load(f)
    features = extractor.extract(text)
    df = pd.DataFrame([features])
    df_row =df[model_feature_order]

    #features         = extractor.extract(text)
    #df_row           = pd.DataFrame([features])

    pred       = model.predict(df_row)[0]
    label      = MODEL_LABEL_MAP.get(pred, "unknown")
    confidence = _confidence_multiclass(model, df_row)
    #confidence = _sklearn_confidence_multiclass(model, df_row)

    return label, 0,0, confidence, features


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def predict_binary_then_model(text, model_type):
    label, prob_ai_bin, prob_human_bin, gen_model, features_binary = predict_binary(text, "binary", model_type)

    if label == 0:
        return {
            "label":            0,
            "probai":       prob_ai_bin,
            "probhuman":    prob_human_bin,
            "probmodel":   None,
            "model_detected":   "Human",
            "model_confidence": 0,
            "gen_model":        "Human",
            "features": features_binary,
        }

    detected_model, prob_ai, prob_human, probmodel,features_model = predict_model(text, "model", model_type)
    return {
        "label":            1,
        "probai":       prob_ai_bin,
        "probhuman":    prob_human_bin,
        "probmodel":       probmodel,
        "model_detected":   detected_model,
        "model_confidence": probmodel,
        "gen_model":        detected_model,
        "features":  features_binary,
    }


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS — sklearn confidence extraction
# ══════════════════════════════════════════════════════════════════════════════

def _sklearn_confidence(model, df_row) -> float | None:
    """Binary confidence from an sklearn pipeline."""
    try:
        clf = model.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            prob = model.predict_proba(df_row)[0]
            return float(max(prob))
        elif hasattr(clf, "decision_function"):
            score = model.decision_function(df_row)[0]
            return float(1 / (1 + np.exp(-abs(score))))  # sigmoid of |score|
    except Exception:
        pass
    return None


def _sklearn_confidence_multiclass(model, df_row) -> float | None:
    """Multiclass confidence from an sklearn pipeline."""
    try:
        clf = model.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            probs = model.predict_proba(df_row)[0]
            return float(max(probs))
        elif hasattr(clf, "decision_function"):
            scores    = model.decision_function(df_row)[0]   # shape (n_classes,)
            exp_s     = np.exp(scores - np.max(scores))      # softmax (stable)
            softmax   = exp_s / exp_s.sum()
            return float(max(softmax))
    except Exception:
        pass
    return None
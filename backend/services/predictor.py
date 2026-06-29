""" from models.model_loader import registry
from pipeline.preprocessing import clean_text
from pipeline.features_extractor import FeatureExtractor
import joblib
import pandas as pd
import numpy as np

def predict_text(text, model_name, model_type):
    if model_name == "binary/model":
        return predict_binary_then_model(text, model_type)
    elif model_name == "binary":
        label, confidence, gen_model = predict_binary(text, model_name, model_type)
        return { "label": label, "confidence": confidence, "gen_model":gen_model }
    elif model_name == "model":
        label, confidence = predict_model(text, model_name, model_type)
        return { "label": "AI", "confidence": confidence,"gen_model":label }


def predict_binary(text, model_name, model_type, reference_models_path="models/models/reference_models_binary.joblib"):
    if model_type == "ml":
        model = registry.ml_models[model_name]
    else:
        model = registry.dl_models[model_name]

    reference_models = joblib.load(reference_models_path)
    extractor = FeatureExtractor(reference_models=reference_models)

    features = extractor.extract(text)
    df_row = pd.DataFrame([features])

    pred = model.predict(df_row)[0]
    label = "AI" if pred == 1 else "Human"

    gen_model = "Binary"

    confidence = None
    try:
        if hasattr(model.named_steps["clf"], "predict_proba"):
            prob = model.predict_proba(df_row)[0]
            confidence = float(max(prob))
        elif hasattr(model.named_steps["clf"], "decision_function"):
            score = model.decision_function(df_row)[0]
            confidence = float(1 / (1 + np.exp(-abs(score))))
    except Exception:
        pass

    return label, confidence, gen_model


def predict_model(text, model_name, model_type, reference_models_path="models/models/reference_models_binary.joblib"):
    if model_type == "ml":
        model = registry.ml_models[model_name]
    else:
        model = registry.dl_models[model_name]

    reference_models = joblib.load(reference_models_path)
    extractor = FeatureExtractor(reference_models=reference_models)

    features = extractor.extract(text)
    df_row = pd.DataFrame([features])

    pred = model.predict(df_row)[0]

    # Multiclass label mapping
    label_map = {0: "deepseek", 1: "gpt", 2: "llama"}
    label = label_map.get(pred, "unknown")

    # For multiclass, predict_proba gives one prob per class — take the max
    confidence = None
    print("c",model.named_steps["clf"]),
    try:
        if hasattr(model.named_steps["clf"], "predict_proba"):
            print("hello")
            probs = model.predict_proba(df_row)[0]
            confidence = float(max(probs))
        elif hasattr(model.named_steps["clf"], "decision_function"):
            print("hello2")
            scores = model.decision_function(df_row)[0]  # shape (n_classes,)
            exp_scores = np.exp(scores - np.max(scores))  # softmax for stability
            softmax = exp_scores / exp_scores.sum()
            confidence = float(max(softmax))
    except Exception:
        pass

    return label, confidence


def predict_binary_then_model(text, model_type):
    label, confidence,gen_model = predict_binary(text, "binary", model_type)

    if label == "Human":
        return {
            "label": "Human",
            "confidence": confidence,
            "model_detected": "Human",
            "model_confidence": 0,
            "gen_model": "Human"
        }

    detected_model, model_confidence = predict_model(text, "model", model_type)
    return {
        "label": "AI",
        "confidence": confidence,
        "model_detected": detected_model,
        "model_confidence": model_confidence,
        "gen_model":detected_model
    } """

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


# ── Label maps ────────────────────────────────────────────────────────────────
BINARY_LABEL_MAP  = {0: "Human", 1: "AI"}
MODEL_LABEL_MAP   = {0: "deepseek", 1: "gpt", 2: "llama"}

BASE_DIR = Path(__file__).parent

REFERENCE_MODELS = (BASE_DIR / "models" / "models" / "reference_models_binary.joblib")


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def predict_text(text, model_name, model_type):
    if model_name == "binary/model":
        return predict_binary_then_model(text, model_type)

    elif model_name == "binary":
        label, confidence, gen_model = predict_binary(text, model_name, model_type)
        return {"label": label, "confidence": confidence, "gen_model": gen_model}

    elif model_name == "model":
        label, confidence = predict_model(text, model_name, model_type)
        return {"label": "AI", "confidence": confidence, "gen_model": label}


# ══════════════════════════════════════════════════════════════════════════════
# BINARY PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def predict_binary(text, model_name, model_type,
                   reference_models_path=REFERENCE_MODELS):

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
    label = BINARY_LABEL_MAP.get(pred, "Unknown")

    confidence = _sklearn_confidence(model, df_row)
    return label, confidence, "Binary"


# ══════════════════════════════════════════════════════════════════════════════
# MODEL DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def predict_model(text, model_name, model_type,
                  reference_models_path=REFERENCE_MODELS):

    if model_type == "dl":
        # Placeholder — add a DL model-detection model here when available
        raise NotImplementedError("DL model-detection not yet implemented.")

    # ── ML path ────────────────────────────────────────────────────────────────
    if model_name not in registry.ml_models:
        raise KeyError(f"ML model '{model_name}' not loaded in registry.")

    model = registry.ml_models[model_name]

    reference_models = joblib.load(reference_models_path)
    extractor        = FeatureExtractor(reference_models=reference_models)
    features         = extractor.extract(text)
    df_row           = pd.DataFrame([features])

    pred       = model.predict(df_row)[0]
    label      = MODEL_LABEL_MAP.get(pred, "unknown")
    confidence = _sklearn_confidence_multiclass(model, df_row)

    return label, confidence


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def predict_binary_then_model(text, model_type):
    label, confidence, gen_model = predict_binary(text, "binary", model_type)

    if label == "Human":
        return {
            "label":            "Human",
            "confidence":       confidence,
            "model_detected":   "Human",
            "model_confidence": 0,
            "gen_model":        "Human",
        }

    detected_model, model_confidence = predict_model(text, "model", model_type)
    return {
        "label":            "AI",
        "confidence":       confidence,
        "model_detected":   detected_model,
        "model_confidence": model_confidence,
        "gen_model":        detected_model,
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
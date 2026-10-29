import os
import json
import math
import time
import logging
import warnings
 
import joblib
import numpy as np
from pathlib import Path
 
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent

BINARY_LABEL_MAP = {0: "Human", 1: "AI"}
MODEL_LABEL_MAP  = {0: "deepseek", 1: "gpt_oss", 2: "llama", 3: "mistral7b", 4: "mistral_nemo"}


 
""" class BinaryClassifier(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.3):
        super().__init__()
        self.bert     = BertModel.from_pretrained(model_name)
        self.dropout  = nn.Dropout(dropout)
        self.fc1      = nn.Linear(768, 256)
        self.relu     = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc2      = nn.Linear(256, 1)
 
    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x   = self.dropout(out.last_hidden_state[:, 0, :])
        x   = self.relu(self.fc1(x))
        x   = self.dropout2(x)
        return self.fc2(x).squeeze(-1) """
 
"""  
class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))
 
    def forward(self, logits):
        return logits / self.temperature.clamp(min=1e-3)
 """
class ModelRegistry:

    def __init__(self):
        self.ml_models = {}
        self.ml_vectorizers = {}
        self.dl_models = {}
        self.dl_vectorizer = {}
        self.ml_dir = BASE_DIR / "ml"

        self.dl_variant:    str | None = None
        self.dl_tokenizer               = None
        self.dl_threshold:  float       = 0.5
        self.dl_temp_weight: float      = 1.0


        self._dl_session    = None   # onnx

    def load_all(self,dl_variant: str= "onnx"):
        self.load_ml("binary")
        self.load_ml("model")
        #self.load_dl("binary",dl_variant)

    def load_ml(self, model_name: str):
        if model_name == "binary":
            self.ml_models["binary"] = joblib.load(BASE_DIR / "models" / "ml" / "binary" /"model_XGB.joblib")
            self.ml_vectorizers["binary"] = joblib.load(BASE_DIR / "models" / "ml" / "binary" /"model_XGB.joblib")
        elif model_name == "model":
            self.ml_models["model"] = joblib.load(BASE_DIR / "models" / "ml" / "multiclass" /"model_MLP.joblib")
            self.ml_vectorizers["model"] = joblib.load(BASE_DIR / "models" / "ml" / "multiclass" /"model_MLP.joblib")
 
    def predict_ml(self, model_name: str, text: str) -> dict:
        if model_name not in self.ml_models:
            raise KeyError(f"ML model '{model_name}' not loaded.")
 
        vec   = self.ml_vectorizers[model_name]
        model = self.ml_models[model_name]
 
        features = vec.transform([text])
        prob      = float(model.predict_proba(features)[0][1])
        label     = int(model.predict(features)[0])
        return {"label": label, "probability": round(prob, 4)}
 
    """ def predict_dl(self, text: str,model_name) -> dict:
        ""Run the loaded DL model. Dispatches to the correct variant.
        if self.dl_variant is None:
            raise RuntimeError("No DL model loaded. Call load_dl() first.")
 
        if self.dl_variant == "statedict":
            return self._infer_statedict(text)
        elif self.dl_variant == "torchscript":
            return self._infer_torchscript(text)
        elif self.dl_variant == "onnx":
            return self._infer_onnx(text)
    """
 
    def status(self) -> dict:
        return {
            "ml_models":      list(self.ml_models.keys()),
            "ml_vectorizers": list(self.ml_vectorizers.keys()),
            "dl_variant":     self.dl_variant,
            "dl_threshold":   self.dl_threshold,
            "dl_temp_weight": self.dl_temp_weight,
            "device":         str(self.device),
        }

registry = ModelRegistry()
#registry.load_all()

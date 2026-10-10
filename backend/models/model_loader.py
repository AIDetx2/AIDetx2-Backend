import os
import json
import math
import time
import logging
import warnings
 
import joblib
import numpy as np
from pathlib import Path
#import torch
#rom torch import nn
#from transformers import BertTokenizer, BertModel
 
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
    #ML_DIR  = BASE_DIR / "ml"
    #DL_BASE = "backend/models/models/dl/DeepLearning"
 
    #DL_DIRS = {
    #    "statedict":   os.path.join(DL_BASE, "v1_statedict"),
    #    "torchscript": os.path.join(DL_BASE, "v2_torchscript"),
    #    "onnx":        os.path.join(DL_BASE, "v3_onnx"),
    #}

    def __init__(self):
        self.ml_models = {}
        self.ml_vectorizers = {}
        self.dl_models = {}
        self.dl_vectorizer = {}
        self.ml_dir = BASE_DIR / "ml"

        # DL — only one variant is loaded at a time
        self.dl_variant:    str | None = None
        self.dl_tokenizer               = None
        self.dl_threshold:  float       = 0.5
        self.dl_temp_weight: float      = 1.0


        # variant-specific handles
        self._dl_model      = None   # statedict / torchscript
        self._dl_scaler     = None   # statedict / torchscript
        self._dl_session    = None   # onnx
 
        #self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        #logger.info(f"ModelRegistry initialised — device: {self.device}")   

    def load_all(self,dl_variant: str= "onnx"):
        self.load_ml("binary")
        self.load_ml("model")
        #self.load_dl("binary",dl_variant)
        #missing dl

    def load_ml(self, model_name: str):
        #print("BASE_DIR:", BASE_DIR)
        #print("Files in BASE_DIR:", list(BASE_DIR.rglob("*.joblib")))
        if model_name == "binary":
            self.ml_models["binary"] = joblib.load(BASE_DIR / "models" / "ml" / "binary" /"model_XGB.joblib")
            self.ml_vectorizers["binary"] = joblib.load(BASE_DIR / "models" / "ml" / "binary" /"model_XGB.joblib")
        elif model_name == "model":
            self.ml_models["model"] = joblib.load(BASE_DIR / "models" / "ml" / "multiclass" /"model_MLP.joblib")
            self.ml_vectorizers["model"] = joblib.load(BASE_DIR / "models" / "ml" / "multiclass" /"model_MLP.joblib")

    """ def load(self,model_name, model_type):
        if model_type.equals("ml"):
            self.load_ml(model_name)
        self.models["default"] = joblib.load("models/models/best_model.joblib")
        self.vectorizers["default"] = joblib.load("models/models/best_model.joblib")
    """

    """ def load_dl(self, model_name: str = "binary", variant: str = "statedict"):
        
        Load a BERT DL model into dl_models[model_name].
 
        model_name: logical name stored in dl_models (e.g. "binary")
        variant:    "statedict" | "torchscript" | "onnx"
        
        if variant not in self.DL_DIRS:
            raise ValueError(f"Unknown DL variant '{variant}'. Choose from: {list(self.DL_DIRS)}")
 
        path = self.DL_DIRS[variant]
        if not os.path.isdir(path):
            raise FileNotFoundError(f"DL artifact directory not found: {path}")
 
        meta = self._load_meta(path)
        self.dl_threshold   = meta["threshold"]
        self.dl_temp_weight = meta["temp_weight"]
        self.dl_variant     = variant
        self.dl_tokenizer   = BertTokenizer.from_pretrained(path)
 
        t0 = time.perf_counter()
 
        if variant == "statedict":
            self._load_statedict(path, meta)
        elif variant == "torchscript":
            self._load_torchscript(path)
        elif variant == "onnx":
            self._load_onnx(path)
 
        # Store in dl_models[model_name] so it's accessible by name
        self.dl_models[model_name] = {
            "variant":    variant,
            "threshold":  self.dl_threshold,
            "temp_weight": self.dl_temp_weight,
            "tokenizer":  self.dl_tokenizer,
            "model":      self._dl_model,    # None for onnx
            "scaler":     self._dl_scaler,   # None for onnx
            "session":    self._dl_session,  # None for statedict/torchscript
        }
 
        elapsed = time.perf_counter() - t0
        logger.info(f"[DL] '{model_name}' ({variant}) loaded in {elapsed:.2f}s  (threshold={self.dl_threshold:.4f})")
 
    # ── DL variant internals ───────────────────────────────────────────────────
 
    def _load_meta(self, path: str) -> dict:
        meta_path = os.path.join(path, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta.json missing in {path}")
        with open(meta_path) as f:
            return json.load(f)
 
    def _load_statedict(self, path: str, meta: dict):
        weights_path = os.path.join(path, "weights.pt")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"weights.pt missing in {path}")
 
        model = BinaryClassifier(meta["model_name"], meta["dropout"])
        model.load_state_dict(
            torch.load(weights_path, map_location=self.device)
        )
        model.eval().to(self.device)
        self._dl_model = model
 
        scaler = TemperatureScaler()
        scaler.temperature = nn.Parameter(torch.tensor([meta["temp_weight"]]))
        self._dl_scaler = scaler.to(self.device)
 
    def _load_torchscript(self, path: str):
        script_path = os.path.join(path, "model_scripted.pt")
        if not os.path.exists(script_path):
            raise FileNotFoundError(f"model_scripted.pt missing in {path}")
 
        model = torch.jit.load(script_path, map_location=self.device)
        model.eval()
        self._dl_model = model
 
        meta = self._load_meta(path)
        scaler = TemperatureScaler()
        scaler.temperature = nn.Parameter(torch.tensor([meta["temp_weight"]]))
        self._dl_scaler = scaler.to(self.device)
 
    def _load_onnx(self, path: str):
        try:
            import onnxruntime as ort
        except ImportError:
            raise RuntimeError(
                "onnxruntime not installed. Run: pip install onnxruntime  "
                "(or onnxruntime-gpu for GPU inference)"
            )
 
        onnx_path = os.path.join(path, "model.onnx")
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"model.onnx missing in {path}")
 
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        self._dl_session = ort.InferenceSession(onnx_path, providers=providers)
  """
    # ── Inference ──────────────────────────────────────────────────────────────
 
    def predict_ml(self, model_name: str, text: str) -> dict:
        """Run an ML model. Returns label (int) and probability (float)."""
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
 
    def _infer_statedict(self, text: str) -> dict:
        enc = self.dl_tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=512, padding=True,
        )
        with torch.no_grad():
            logits = self._dl_model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            )
            logits = self._dl_scaler(logits)
            prob   = torch.sigmoid(logits).item()
        return {"label": int(prob > self.dl_threshold), "probability": round(prob, 4)}
 
    def _infer_torchscript(self, text: str) -> dict:
        enc = self.dl_tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=512, padding=True,
        )
        with torch.no_grad():
            logits = self._dl_model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            )
            logits = self._dl_scaler(logits)
            prob   = torch.sigmoid(logits).item()
        return {"label": int(prob > self.dl_threshold), "probability": round(prob, 4)}
 
    def _infer_onnx(self, text: str) -> dict:
        enc = self.dl_tokenizer(
            text, return_tensors="np",
            truncation=True, max_length=512, padding="max_length",
        )
        logit = self._dl_session.run(
            ["logits"],
            {
                "input_ids":      enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]
        logit /= self.dl_temp_weight
        prob   = 1 / (1 + math.exp(-float(logit)))
        return {"label": int(prob > self.dl_threshold), "probability": round(prob, 4)} """
 
    # ── Status ─────────────────────────────────────────────────────────────────
 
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

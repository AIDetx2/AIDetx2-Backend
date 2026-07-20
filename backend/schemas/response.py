from pydantic import BaseModel
from schemas.window import WindowPrediction
""" from backend.schemas.window import WindowPrediction  """
from typing import List, Literal


class PredictionResponse(BaseModel):
    model: str
    window_type: Literal["words", "chars"]
    window_size: int
    stride: int
    results: List[WindowPrediction]
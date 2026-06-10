from pydantic import BaseModel
from typing import List

class WindowPrediction(BaseModel):
    start: int
    end: int
    score: float
    gen_model: str
    label: str 
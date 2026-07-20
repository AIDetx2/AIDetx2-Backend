from pydantic import BaseModel, Field
from typing import Dict

class WindowPrediction(BaseModel):
    start: int
    end: int
    probai: float
    probhuman:float
    probmodel: float | None = None
    gen_model: str
    label: str 
    features: Dict[str, float] = Field(default_factory=dict)
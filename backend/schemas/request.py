from pydantic import BaseModel
from typing import Literal

class ClassificationRequest(BaseModel):
    text: str
    model_type: str
    model_name: str
    window_type: Literal["words", "chars"]
    
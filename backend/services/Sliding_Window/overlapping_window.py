from typing import List
""" from services.predictor import predict_text  # your function  """
from backend.services.predictor import predict_text  # your function

class OverlappingWindow:

    def __init__(self, block_size: int, stride: int, model_name: str,model_type: str):
        self.block_size = block_size
        self.stride = stride
        self.model_name = model_name
        self.model_type = model_type

    def split_text(self, text: str):
        words = text.split()
        blocks = []

        if len(words) < self.block_size:
            return blocks

        for i in range(0, len(words) - self.block_size + 1, self.stride):
            block_words = words[i:i + self.block_size]
            block_text = " ".join(block_words)

            start_char = len(" ".join(words[:i])) + (1 if i > 0 else 0)
            end_char = start_char + len(block_text)
            
            blocks.append({
                "text": block_text,
                "start": start_char,
                "end" : end_char
            })

        return blocks

    def predict(self, text: str):
        blocks = self.split_text(text)
        results = []

        for block in blocks:
            response = predict_text(block["text"], self.model_name,self.model_type)

            results.append({
                "start": block["start"],
                "end": block["end"],
                "probai": response["probai"],
                "probhuman":response["probhuman"],
                "probmodel":response["probmodel"],
                "label": response["label"],
                "gen_model": response["gen_model"],
                "features": response["features"]
            })

        return results
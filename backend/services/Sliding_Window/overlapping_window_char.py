from typing import List
""" from services.predictor import predict_text """
from backend.services.predictor import predict_text

class OverlappingWindowChar:

    def __init__(self, block_size: int, stride: int, model_name: str, model_type: str):
        """
        :param block_size: number of characters per block
        :param stride: number of characters to slide each time
        """
        self.block_size = block_size
        self.stride = stride
        self.model_name = model_name
        self.model_type = model_type

    def split_text(self, text: str) -> List[dict]:
        blocks = []

        if len(text) < self.block_size:
            return blocks

        for i in range(0, len(text) - self.block_size + 1, self.stride):
            block_text = text[i:i + self.block_size]

            # Avoid cutting in the middle of a word — snap to nearest space
            end = i + self.block_size
            if end < len(text) and text[end] != " ":
                # Extend forward to end of word
                while end < len(text) and text[end] != " ":
                    end += 1
            
            block_text = text[i:end]

            blocks.append({
                "text": block_text,
                "start": i,
                "end": end
            })

        return blocks

    def predict(self, text: str) -> List[dict]:
        blocks = self.split_text(text)
        results = []

        for block in blocks:
            response = predict_text(block["text"], self.model_name, self.model_type)
            #print("Response", response)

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
""" from typing import List

class OverlappingWindow:
    Overlapping sliding window for text detection.

    def __init__(self, model, block_size: int, stride: int):
        :param model: trained ML model to predict block labels
        :param block_size: number of words per block
        :param stride: number of words to slide each time
        self.model = model
        self.block_size = block_size
        self.stride = stride

    def split_text(self, text: str) -> List[str]:
        Split text into overlapping blocks.
        words = text.split()
        if len(words) < self.block_size:
            return []

        blocks = []
        for i in range(0, len(words) - self.block_size + 1, self.stride):
            blocks.append(" ".join(words[i:i + self.block_size]))
        return blocks

    def predict(self, text: str):
        
        Predict labels for each block and aggregate for document.

        blocks = self.split_text(text)
        predictions = [self.model.predict([b])[0] for b in blocks]

        # Weighted or simple majority aggregation
        doc_label = max(set(predictions), key=predictions.count)
        return {
            "blocks": [{"text": b, "prediction": p} for b, p in zip(blocks, predictions)],
            "document_prediction": doc_label
        } """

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

            # Approximate char index (simple but works)
            #start_char = len(" ".join(words[:i]))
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
            #print("Response",response)
        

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
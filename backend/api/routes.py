""" from fastapi import APIRouter
from services.Sliding_Window.overlapping_window import OverlappingWindow
from schemas.response import PredictionResponse
from schemas.request import ClassificationRequest
from services.predictor import predict_text

router = APIRouter()


def get_window_config_chars(text:str):
    pass

def get_window_config_words(text: str):
    word_count = len(text.split())

    if word_count < 200:
        return None, None  # no sliding window → single prediction

    elif word_count < 1000:
        return 100, 50

    elif word_count < 3000:
        return 150, 75

    else:
        return 200, 100

@router.post("/predict", response_model=PredictionResponse)
def predict(request: ClassificationRequest):
    if request.window_type == "words":
    window_size, stride = get_window_config_words(request.text)
    

    if window_size is None:
        label, confidence = predict_text(request.text, request.model_type,request.model_name)

        return {
            "model": request.model,
            "window_size": 0,
            "stride": 0,
            "results": [
                {
                    "start": 0,
                    "score": float(confidence.strip("%")) / 100,
                    "label": label
                }
            ]
        }
    
    window = OverlappingWindow(
        block_size=window_size,
        stride=stride,
        model_name=request.model_name,
        model_type=request.model_type
    )

    print

    results = window.predict(request.text)


    return {
        "model": request.model_name,
        "window_size": window_size,
        "stride": stride,
        "results": results,
    } """

from fastapi import APIRouter, HTTPException
""" from services.Sliding_Window.overlapping_window import OverlappingWindow
from services.Sliding_Window.overlapping_window_char import OverlappingWindowChar
from schemas.response import PredictionResponse
from schemas.request import ClassificationRequest
from services.predictor import predict_text """
from backend.services.Sliding_Window.overlapping_window import OverlappingWindow
from backend.services.Sliding_Window.overlapping_window_char import OverlappingWindowChar
from backend.schemas.response import PredictionResponse
from backend.schemas.request import ClassificationRequest
from backend.services.predictor import predict_text 

router = APIRouter()


def get_window_config_words(text: str):
    word_count = len(text.split())

    if word_count < 200:
        return None, None
    elif word_count < 1000:
        return 100, 50
    elif word_count < 3000:
        return 150, 75
    else:
        return 200, 100


def get_window_config_chars(text: str):
    char_count = len(text)

    if char_count < 1000:
        return None, None
    elif char_count < 5000:
        return 500, 250
    elif char_count < 15000:
        return 750, 375
    else:
        return 1000, 500


def get_window_config(text: str, window_type: str):
    if window_type == "words":
        return get_window_config_words(text)
    elif window_type == "chars":
        return get_window_config_chars(text)
    else:
        raise HTTPException(status_code=400, detail=f"Invalid window_type '{window_type}'. Must be 'words' or 'chars'.")


def build_window(window_type: str, block_size: int, stride: int, model_name: str, model_type: str):
    if window_type == "words":
        return OverlappingWindow(
            block_size=block_size,
            stride=stride,
            model_name=model_name,
            model_type=model_type
        )
    elif window_type == "chars":
        return OverlappingWindowChar(
            block_size=block_size,
            stride=stride,
            model_name=model_name,
            model_type=model_type
        )


@router.post("/predict", response_model=PredictionResponse)
def predict(request: ClassificationRequest):
    window_size, stride = get_window_config(request.text, request.window_type)

    # Short text — skip sliding window, single prediction
    if window_size is None:
        response = predict_text(request.text, request.model_name, request.model_type)

        return {
            "model": request.model_name,
            "window_type": request.window_type,
            "window_size": 0,
            "stride": 0,
            "results": [
                {
                    "start": 0,
                    "end": len(request.text),
                    "score": response["confidence"],
                    "label": response["label"],
                    "gen_model": response["gen_model"]
                }
            ]
        }

    window = build_window(
        window_type=request.window_type,
        block_size=window_size,
        stride=stride,
        model_name=request.model_name,
        model_type=request.model_type
    )

    results = window.predict(request.text)

    return {
        "model": request.model_name,
        "window_type": request.window_type,
        "window_size": window_size,
        "stride": stride,
        "results": results,
    }
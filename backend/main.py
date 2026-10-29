# AIDetx2 - Web interface for AI-generated text detection.
# Copyright (C) 2026 Diogo Silva
# Licensed under the GNU GPL-3.0-or-later.
# See the LICENSE file for details.

from fastapi import FastAPI
""" from api.routes import router
from models.model_loader import registry """
from backend.api.routes import router
from backend.models.model_loader import registry
from contextlib import asynccontextmanager
import nltk
from fastapi.middleware.cors import CORSMiddleware



@asynccontextmanager
async def load_models(app: FastAPI):
    #registry.load_all()
    registry.load_all(dl_variant="statedict")
    nltk.download('punkt_tab')
    nltk.download('averaged_perceptron_tagger_eng')

    yield

app = FastAPI(lifespan=load_models)

origins = [
    "http://localhost:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "https://aidetx2.github.io",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(router)
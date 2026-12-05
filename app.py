"""Small HTTP wrapper around OpenThai2.0-NLP-Core-Lite (CPU, ONNX int8)."""
import os
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel
from iapp_ai.nlp import NLPCore

nlp = NLPCore(threads=int(os.getenv("NLP_THREADS", "2")))
app = FastAPI(title="OpenThai2.0 NLP Core Lite")


class TextIn(BaseModel):
    text: str


class TokenizeIn(TextIn):
    unit: Literal["short", "long", "minimal"] | None = None


def _jsonable(obj):
    """Best-effort conversion of result objects to JSON-friendly data."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, (list, tuple)):
        return [_jsonable(o) for o in obj]
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: _jsonable(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tokenize")
def tokenize(body: TokenizeIn):
    kwargs = {"unit": body.unit} if body.unit else {}
    return {"tokens": _jsonable(nlp.tokenize(body.text, **kwargs))}


@app.post("/sentences")
def sentences(body: TextIn):
    return {"sentences": _jsonable(nlp.sent_tokenize(body.text))}


@app.post("/pos")
def pos(body: TextIn):
    return {"pos": _jsonable(nlp.pos_tag(body.text))}


@app.post("/ner")
def ner(body: TextIn):
    return {"entities": _jsonable(nlp.analyze(body.text, tasks=["ner"]).entities)}


@app.post("/analyze")
def analyze(body: TextIn):
    doc = nlp.analyze(body.text)
    return {
        "sentences": [
            {
                "words": [
                    {"id": w.id, "text": w.text, "upos": w.upos, "head": w.head, "deprel": w.deprel}
                    for w in s.words
                ]
            }
            for s in doc.sentences
        ],
        "entities": _jsonable(getattr(doc, "entities", [])),
    }

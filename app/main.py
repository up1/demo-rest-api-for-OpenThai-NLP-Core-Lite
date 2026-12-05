import dataclasses
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel
import openthai_nlp_core_lite as nlp

app = FastAPI(title="OpenThai2.0 NLP Core Lite")


class Text(BaseModel):
    text: str


def to_json(o):
    """Best-effort conversion of library objects to JSON-friendly data."""
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {k: to_json(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, dict):
        return {k: to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    if hasattr(o, "__dict__"):
        return {k: to_json(v) for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tokenize")
def tokenize(body: Text, unit: Literal["long", "short", "minimal"] = "short"):
    return {"tokens": nlp.tokenize(body.text, unit=unit)}


@app.post("/sentences")
def sentences(body: Text):
    return {"sentences": nlp.sent_tokenize(body.text)}


@app.post("/clauses")
def clauses(body: Text):
    return {"clauses": nlp.clause_tokenize(body.text)}


@app.post("/pos")
def pos(body: Text, tagset: Literal["ud", "orchid"] = "ud"):
    return {"tags": nlp.pos_tag(body.text, tagset=tagset)}


@app.post("/ner")
def ner(body: Text):
    return {"entities": to_json(nlp.ner(body.text))}


@app.post("/dependency")
def dependency(body: Text):
    return {"trees": to_json(nlp.dependency_parse(body.text))}


@app.post("/constituency")
def constituency(body: Text):
    return {"trees": to_json(nlp.constituency_parse(body.text))}

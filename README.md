# OpenThai2.0 NLP Core Lite with Docker

HTTP API (FastAPI) around [iapp/OpenThai2.0-NLP-Core-Lite](https://huggingface.co/iapp/OpenThai2.0-NLP-Core-Lite),
a CPU-only Thai NLP model (ONNX int8, ~31 MB): word/sentence splitting, POS, dependency parsing, NER.

## 1. Structure

```
ml-thai-tokenizer/
├── Dockerfile          # python:3.11-slim, installs deps, runs uvicorn on :8000
├── docker-compose.yml  # builds the image, maps port 8000, sets NLP_THREADS
├── app.py              # FastAPI wrapper (endpoints below)
├── requirements.txt    # iapp-ai[nlp], fastapi, uvicorn
├── .dockerignore
└── README.md
```

Endpoints

| Path         | Description                                         |
|--------------|-----------------------------------------------------|
| `GET /health`| Health check                                        |
| `POST /tokenize`  | Word segmentation (optional `unit`: short/long/minimal) |
| `POST /sentences` | Sentence splitting                                  |
| `POST /pos`       | POS tagging                                         |
| `POST /ner`       | Named entities                                      |
| `POST /analyze`   | Words with POS, head, deprel, plus entities         |

Interactive documentation: http://localhost:8000/docs

## 2. Steps to run

Requires Docker with Compose.

```bash
# 1. Build and start
docker compose up --build -d

# 2. Check it is up
curl localhost:8000/health

# 3. Try it
curl -X POST localhost:8000/tokenize \
  -H 'content-type: application/json' \
  -d '{"text":"นักเรียนอ่านหนังสือในห้องสมุด"}'

curl -X POST localhost:8000/sentences \
  -H 'content-type: application/json' \
  -d '{"text":"นักเรียนอ่านหนังสือในห้องสมุด"}'

curl -X POST localhost:8000/analyze  \
  -H 'content-type: application/json'  \
  -d '{"text":"นักเรียนอ่านหนังสือในห้องสมุด"}' \

# 4. View logs / stop
docker compose logs -f
docker compose down
```

Config: set `NLP_THREADS` in [docker-compose.yml](docker-compose.yml) (default 2).
No GPU needed.

## Notes

- The model is licensed CC-BY-SA-4.0; check terms before redistributing the image.
- Endpoints are written from the model card's usage examples; if `pip install iapp-ai[nlp]` fails,
  use `openthai2.0-nlp-core-lite` (import `openthai_nlp_core_lite`) and adjust `app.py`.

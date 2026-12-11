"""Minimal OpenAI-compatible /v1/embeddings server for BAAI/bge-m3 (normalised vectors), used by the patched CHESS.

CHESS calls langchain's OpenAIEmbeddings (check_embedding_ctx_length=False, so `input` is a list of strings); the
openai client asks for base64 by default, so both "float" and "base64" (float32 little-endian) are answered.
Run: python embed_server.py [--port 8001] [--device cuda:1|cpu]
"""
import argparse
import base64
import threading

import numpy as np
import uvicorn
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8001)
ap.add_argument("--device", default="cpu")
ap.add_argument("--model", default="BAAI/bge-m3")
a = ap.parse_args()

# load on CPU, cast to fp16, then move: the GPU never holds the fp32 copy (it must share GPU 1 with vLLM)
model = SentenceTransformer(a.model, device="cpu")
if a.device.startswith("cuda"):
    import torch
    model.half()
    model.to(a.device)
    torch.cuda.empty_cache()
model.max_seq_length = 512
lock = threading.Lock()
app = FastAPI()
stats = {"requests": 0, "texts": 0}


@app.get("/health")
def health():
    return {"ok": True, **stats}


@app.post("/v1/embeddings")
def embeddings(body: dict):
    inp = body["input"]
    if isinstance(inp, str):
        inp = [inp]
    if inp and not isinstance(inp[0], str):
        raise ValueError("token-id input is not supported: use check_embedding_ctx_length=False")
    with lock:
        vec = model.encode(inp, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        stats["requests"] += 1
        stats["texts"] += len(inp)
    b64 = body.get("encoding_format") == "base64"
    data = [{"object": "embedding", "index": i,
             "embedding": base64.b64encode(v.tobytes()).decode() if b64 else v.tolist()} for i, v in enumerate(vec)]
    return {"object": "list", "data": data, "model": a.model, "usage": {"prompt_tokens": 0, "total_tokens": 0}}


uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")

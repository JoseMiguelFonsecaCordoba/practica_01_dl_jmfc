from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000").rstrip("/")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
STATIC_DIR = Path(__file__).resolve().parents[1] / "gui"
SYSTEM_PROMPT = (
    "Eres un tutor de inteligencia artificial y aprendizaje profundo. "
    "Responde siempre en español, de forma clara y precisa. "
    "En esta aplicación, Transformer se refiere a la arquitectura de redes "
    "neuronales para lenguaje, no a transformadores eléctricos. "
    "Referencia técnica: en self-attention, Q=XW_Q, K=XW_K y V=XW_V; "
    "las tres proyecciones se calculan desde las representaciones de la misma "
    "secuencia X. Q (Query) expresa qué información busca cada posición; "
    "K (Key) permite puntuar la relevancia de cada posición; V (Value) "
    "contiene la información que se combina. La salida es "
    "softmax(QK^T/sqrt(d_k))V. Q, K y V no representan tokens pasado, actual "
    "y futuro. Al explicar el concepto, sigue esta referencia y no inventes "
    "analogías. Responde en 2 a 4 frases breves. Si la pregunta es ambigua, "
    "pide una aclaración."
)

app = FastAPI(title="Transformer Lab", version="0.1.0")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=24)
    max_tokens: int = Field(default=256, ge=1, le=512)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)


@app.get("/api/health")
async def health() -> dict[str, str]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{VLLM_BASE_URL}/health")
            response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=503,
            detail=f"vLLM is not ready: {error}",
        ) from error
    return {"status": "ok", "engine": "vLLM", "model": MODEL_ID}


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, str]:
    if not any(message.role == "user" for message in request.messages):
        raise HTTPException(status_code=422, detail="At least one user message is required")

    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            *[
                message.model_dump()
                for message in request.messages
                if message.role != "system"
            ],
        ],
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
    }
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(
                f"{VLLM_BASE_URL}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise HTTPException(
            status_code=502,
            detail=f"vLLM returned HTTP {error.response.status_code}",
        ) from error
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Could not connect to vLLM: {error}",
        ) from error

    result = response.json()
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise HTTPException(
            status_code=502,
            detail="vLLM returned an unexpected response",
        ) from error
    return {"content": content, "model": MODEL_ID}


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=503, detail="GUI has not been generated yet")
    return FileResponse(index_path)


app.mount(
    "/",
    StaticFiles(directory=STATIC_DIR, check_dir=False),
    name="gui",
)

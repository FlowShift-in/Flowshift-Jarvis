"""IRIS AI backend: FastAPI + Uvicorn. Serves the WebSocket voice pipeline, status API and the built frontend."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .engines import Engines
from .websocket.handler import handle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "google_genai", "huggingface_hub", "phonemizer"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

engines = Engines(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(engines.initialize())
    yield
    task.cancel()
    await engines.close()


app = FastAPI(title="IRIS AI", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins), allow_methods=["GET"],
                   allow_headers=["*"])


@app.get("/api/status")
async def status():
    return JSONResponse(engines.status())


@app.get("/api/health")
async def health():
    return {"ok": True, "ready": engines.ready}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await handle(ws, engines, settings)


dist = settings.frontend_dist
if (dist / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}")
    async def spa(path: str):
        f = (dist / path).resolve()
        if path and f.is_file() and dist.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(dist / "index.html")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router


def create_app() -> FastAPI:
    app = FastAPI(title="LoopLlama", version="0.2.0", description="Local-first chat with self-verification loops")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(chat_router, prefix="/api")
    app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")
    return app


app = create_app()

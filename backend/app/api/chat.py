from fastapi import APIRouter, HTTPException

from app.core.schemas import ChatRequest, ChatResponse
from app.services.logging_utils import configure_logging
from app.services.loop_controller import LoopController
from app.services.ollama_client import OllamaClient
from app.services.web_retrieval import DuckDuckGoRetriever

router = APIRouter(tags=["chat"])
configure_logging()


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    controller = LoopController(llm_client=OllamaClient(), retriever=DuckDuckGoRetriever())
    try:
        return await controller.run_chat_turn(payload.message, payload.show_reasoning_summary)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LoopLlama failed: {exc}") from exc

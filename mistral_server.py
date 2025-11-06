#!/usr/bin/env python3
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

from agent import llm  # adjust import path



# ---- Define request/response models ----
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: int = 1024
    temperature: float = 0.7

class ChatChoiceMessage(BaseModel):
    role: str
    content: str

class ChatChoice(BaseModel):
    index: int
    message: ChatChoiceMessage
    finish_reason: Optional[str] = "stop"

class ChatResponse(BaseModel):
    # id: str
    # object: str = "chat.completion"
    # model: str
    choices: List[ChatChoice]

# ---- Fake local inference (replace with your real model call) ----
def run_local_model(model: str, messages: List[ChatMessage], max_tokens: int, temperature: float) -> str:
    # Convert ChatMessage list to HumanMessage/SystemMessage if needed
    from langchain_core.messages import HumanMessage, SystemMessage
    formatted_msgs = []
    for m in messages:
        if m.role == "user":
            formatted_msgs.append(HumanMessage(content=m.content))
        else:
            formatted_msgs.append(SystemMessage(content=m.content))
    response = llm.invoke(formatted_msgs)
    return response.content

# ---- FastAPI app ----
app = FastAPI(title="Local LLM Server")

# Allow local dev from browser or LangGraph
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    reply = run_local_model(req.model, req.messages, req.max_tokens, req.temperature)
    return ChatResponse(
        id="chatcmpl-local-1",
        model=req.model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatChoiceMessage(role="assistant", content=reply),
                finish_reason="stop",
            )
        ],
    )
if __name__ == "__main__":
    uvicorn.run("mistral_server:app", host="0.0.0.0", port=8000, reload=True)

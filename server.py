from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict
from datetime import datetime, timedelta
import logging
import time
import asyncio

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from tools import ch_client
from summarise import summarize_session
from guidelines_context import get_guidelines_context
from system_message import system_context, tool_context
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

INACTIVITY_TIMEOUT = timedelta(minutes=1)

# In-memory session store
sessions: Dict[str, Dict] = {}

guidelines_context_chunk = get_guidelines_context() or ""

class ChatRequest(BaseModel):
    google_user_id: str
    email: str
    name: str
    text: str

@app.post("/chat")
async def chat(req: ChatRequest):
    uid = req.google_user_id
    now = datetime.now()
    start = time.time()

    # load or init history from ClickHouse
    sel = ch_client.query(
        "SELECT messages, username FROM vani_sessions WHERE session_id = {uid:String}",
        parameters={"uid": uid}
    )
    if not sel.result_rows:
        ch_client.command(
            """
            INSERT INTO vani_sessions (session_id, username, created_at, last_active_at, messages)
            VALUES ({uid:String}, {uname:String}, now(), now(), [])
            """,
            parameters={"uid": uid, "uname": req.name}
        )
        history = ""
        username = req.name
    else:
        history, username = sel.result_rows[0]

    # init session
    sess = sessions.setdefault(uid, {
        "messages": [],
        "memory_context": history,
        "username": username,
        "last_message_time": now,
        "static_injected": False,
        "summary_done": False,
    })

    # seed static contexts once
    if not sess["static_injected"]:
        ts = now.strftime("%Y-%m-%d %H:%M:%S")
        sess["messages"] = [
            SystemMessage(content=system_context.format(current_time=ts)),
            SystemMessage(content=guidelines_context_chunk),
            SystemMessage(content=tool_context),
        ]
        sess["static_injected"] = True
        logging.info("Static contexts seeded for %s", uid)

    # append human message
    sess["messages"].append(HumanMessage(content=req.text))
    sess["last_message_time"] = now
    sess["summary_done"] = False

    # prepare state for routing
    state = {
        "messages": sess["messages"],
        "memory_context": sess["memory_context"],
        "username": sess["username"],
        "session_id": uid,
        "ch_client": ch_client,
        "system_context": sess["messages"][0] if len(sess["messages"]) > 0 else None,
        "guidelines_context": sess["messages"][1] if len(sess["messages"]) > 1 else None,
        "tools_prompts": sess["messages"][2] if len(sess["messages"]) > 2 else None,
        "memory_context_msg": (
            SystemMessage(content=sess["memory_context"]) if isinstance(sess.get("memory_context"), str) and sess["memory_context"].strip() else None
        ),
    }

    # Use the graph for processing with a short timeout
    try:
        from agent import graph  # ensure latest graph version
        out = await asyncio.wait_for(asyncio.to_thread(graph.invoke, state), timeout=8)
    except Exception as e:
        logging.error(f"Error in graph execution: {e}")
        return {"reply": "Sorry, I encountered an error processing your request.", "latency": time.time() - start}



    # update messages and extract reply
    sess["messages"] = out.get("messages", sess["messages"])
    last_ai = next((m for m in sess["messages"][::-1] if isinstance(m, AIMessage)), None)
    reply = last_ai.content if last_ai else "Sorry, I couldn't respond."

    # pick up any tool_calls the node attached
    tool_calls = out.get("tool_calls", out.get("tool_calls", [])) or []
    # also accept state["tool_calls"] set earlier
    if not tool_calls:
        tool_calls = out.get("tool_calls", []) or []

    latency = time.time() - start
    return {
        "response": reply,
        "tool_calls": tool_calls,
        "latency": latency
    }



from agent import graph

async def background_summarizer():
    while True:
        await asyncio.sleep(30)
        now = datetime.utcnow()
        for uid, sess in sessions.items():
            if not sess["summary_done"]:
                idle = (now - sess["last_message_time"]).total_seconds()
                if idle > INACTIVITY_TIMEOUT.total_seconds():
                    logging.info("Idle detected—summarizing %s", uid)
                    state = {
                        "messages": sess["messages"],
                        "memory_context": sess["memory_context"],
                        "session_id": uid,
                        "ch_client":   ch_client,
                        "done":        True,
                    }
                    out = graph.invoke(state, start_node="summarize")
                    sess["memory_context"] = state["memory_context"]
                    sess["messages"]       = out["messages"]
                    sess["summary_done"]   = True
                    logging.info("Background summarization complete for %s", uid)



@app.on_event("startup")
async def startup():
    logging.info("Starting background summarizer")
    asyncio.create_task(background_summarizer())

# patched_agent.py
from typing import TypedDict, Annotated, Any, List, Dict
from datetime import datetime
import os
import re
from dotenv import load_dotenv

# langchain message wrappers
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.messages import SystemMessage as LCSystemMessage  # alias if needed

# local modules
from guidelines_context import get_guidelines_context
from system_message import (
    system_context, tool_context, bank_opening_system_prompt,
    personal_loan_system_prompt, life_insurance_system_prompt,
    vehicle_insurance_system_prompt
)
from bank_opening_context import get_bank_opening_context
from personal_loan_context import get_personal_loan_context
from life_insurance_context import get_life_insurance_context
from vehicle_insurance_context import get_vehicle_insurance_context
from summarise import summarize_session
from tools import get_user_info_by_name

# LangGraph
from langgraph.graph import START, StateGraph, MessagesState, END

load_dotenv()

##################################################################################################
import requests
import json

class LocalChatModel:
    """
    Calls an external Local LLM API (expected JSON reply).
    Expected server response JSON format (recommended):
    {
      "response": "assistant text",
      "tool_calls": [ {"name":"get_user_info_by_name", "args": {"identifier":"..."} , "id":"1"} ]
    }
    The model will attach `.tool_calls` attribute to returned AIMessage if present.
    """
    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.tools = []

    def bind_tools(self, tools):
        """Attach callable tools (list of callables)."""
        self.tools = tools
        return self

    def _serialize_messages(self, messages: List[Any]) -> List[Dict[str, str]]:
        chat_messages = []
        for msg in messages:
            # Accept objects with .content and role detection
            content = getattr(msg, "content", str(msg))
            role = getattr(msg, "role", None) or getattr(msg, "_role", None)
            if isinstance(msg, SystemMessage):
                r = "system"
            elif isinstance(msg, HumanMessage):
                r = "user"
            elif isinstance(msg, AIMessage):
                r = "assistant"
            else:
                # fallback: if role string is present, use it; else user
                r = role if isinstance(role, str) else "user"
            chat_messages.append({"role": r, "content": content})
        return chat_messages

    def invoke(self, messages: List[Any]) -> AIMessage:
        payload = {"messages": self._serialize_messages(messages)}
        try:
            resp = requests.post(self.endpoint, json=payload, timeout=20)
            resp.raise_for_status()
            result = resp.json()
        except Exception as e:
            # graceful fallback
            print(f"[LocalChatModel] Error contacting model endpoint: {e}")
            return AIMessage(content="Sorry, I couldn’t reach the model server right now.")

        # Parse response content
        text = result.get("response") or result.get("text") or ""
        amsg = AIMessage(content=text)

        # Parse tool calls if present (list of dicts)
        tool_calls = result.get("tool_calls") or result.get("tools") or []
        # Attach tool_calls attribute (list of dicts) so downstream code can inspect/execute
        setattr(amsg, "tool_calls", tool_calls)
        return amsg

# Init local model
llm = LocalChatModel(endpoint=os.getenv("LOCAL_LLM_ENDPOINT", "http://27.111.72.55:1603/chat"))
tools = [get_user_info_by_name]
llm_with_tools = llm.bind_tools(tools)

current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
guidelines_context_chunk = get_guidelines_context()
system_context_chunk = system_context.format(current_time=current_time)

# Agent state type
class AgentState(TypedDict, total=False):
    messages: Annotated[list, Any]
    router_decision: str
    normal: bool
    personal_loan: bool
    bank_opening: bool
    life_insurance: bool
    vehicle_insurance: bool
    terminate: bool
    awaiting_option: bool
    skip_options: bool
    done: bool
    system_context: SystemMessage
    guidelines_context: SystemMessage
    tools_prompts: SystemMessage
    memory_context: str
    memory_context_msg: SystemMessage
    session_id: str
    ch_client: Any

# Context nodes
def system_context_node(state: MessagesState):
    state["system_context"] = SystemMessage(content=system_context_chunk)
    return {"messages": state.get("messages", [])}

def guidelines_context_node(state: MessagesState):
    state["guidelines_context"] = SystemMessage(content=guidelines_context_chunk or "")
    return {"messages": state.get("messages", [])}

def tools_use_prompt(state: MessagesState):
    state["tools_prompts"] = SystemMessage(content=tool_context)
    return {"messages": state.get("messages", [])}

def memory_context_node(state: MessagesState):
    memory_content = state.get("memory_context", "")
    if memory_content and memory_content.strip():
        state["memory_context_msg"] = SystemMessage(content=memory_content)
    else:
        state.pop("memory_context_msg", None)
    return {"messages": state.get("messages", [])}

# Router (store decision)
def dynamic_router(state: MessagesState) -> str:
    if not state.get("messages"):
        return "general"
    user_msg = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            user_msg = msg.content.lower()
            break
    if not user_msg:
        return "general"

    if any(k in user_msg for k in ["loan", "personal loan"]):
        return "personal_loan"
    if any(k in user_msg for k in ["open account", "savings", "new account", "bank account"]):
        return "bank_opening"
    if any(k in user_msg for k in ["life insurance", "term plan", "premium"]):
        return "life_insurance"
    if any(k in user_msg for k in ["vehicle insurance", "car insurance", "bike insurance"]):
        return "vehicle_insurance"
    if any(k in user_msg for k in ["gold price", "gold rate", "jewellery"]):
        return "gold_info"
    if any(k in user_msg for k in ["transaction", "txn", "payment", "failed", "merchant", "amount", "transaction id", "refund"]):
        return "transactions"

    # Fallback to LLM classification (short)
    router_prompt = HumanMessage(content=(
        "Classify the user intent into one of: 'normal', 'personal_loan', 'bank_opening', 'life_insurance', 'vehicle_insurance', 'transactions'. "
        f"User message: \"{user_msg}\". Reply with exactly one word."
    ))
    try:
        resp = llm.invoke([router_prompt])
        cat = resp.content.strip().lower()
        if cat in ["normal","personal_loan","bank_opening","life_insurance","vehicle_insurance","transactions"]:
            return cat
    except Exception as e:
        print(f"[dynamic_router] LLM error: {e}")
    return "general"

def router_node(state: MessagesState):
    decision = dynamic_router(state)
    print(f"[ROUTER NODE] Routed to: {decision}")
    state["router_decision"] = decision
    return {"router_decision": decision, "messages": state.get("messages", [])}

def get_message_role(msg):
    for attr in ['role','_role','type']:
        if hasattr(msg, attr):
            return getattr(msg, attr)
    return 'unknown'

# NORMAL node (general conversation + transaction detection fallback)
def normal_node(state: MessagesState):
    print("[NORMAL] Processing normal domain request")
    raw_messages = state.get("messages", [])
    wrapped = []
    for m in raw_messages:
        if isinstance(m, (HumanMessage, AIMessage, SystemMessage)):
            wrapped.append(m)
        elif isinstance(m, str):
            wrapped.append(HumanMessage(content=m))
        else:
            wrapped.append(HumanMessage(content=str(m)))
    state["messages"] = wrapped
    messages = wrapped

    # determine if this is a transaction query heuristically
    last_message = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_message = msg.content.lower()
            break
    transaction_keywords = ["transaction", "payment", "refund", "status", "merchant", "amount", "txn", "id"]
    is_transaction_query = any(k in last_message for k in transaction_keywords)
    print(f"[NORMAL] Is transaction query: {is_transaction_query}")

    # build prompt
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    if state.get("tools_prompts"):
        prompt.append(state["tools_prompts"])
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])

    full_messages = prompt + messages

    try:
        if is_transaction_query:
            # Ask LLM to identify transaction identifier string (tool arg) and optionally request tool invocation
            # We'll call the LLM asking for a single-line JSON that indicates whether to call tool and args.
            tool_request_instruction = SystemMessage(content=(
                "If you need to fetch transaction details, respond with JSON exactly in the form: "
                '{"call_tool": true, "tool_name": "get_user_info_by_name", "identifier": "<identifier>"} '
                "If no tool is needed, respond with: {'call_tool': false} . No extra text."
            ))
            classifier_prompt = [tool_request_instruction] + messages[-2:]
            resp = llm.invoke(classifier_prompt)
            # parse JSON from resp.content
            call_tool = False
            tool_name = None
            identifier = None
            try:
                parsed = json.loads(resp.content.strip())
                call_tool = bool(parsed.get("call_tool", False))
                tool_name = parsed.get("tool_name")
                identifier = parsed.get("identifier")
            except Exception as e:
                print("[NORMAL] Could not parse tool request JSON, falling back to heuristics.", e)

            if call_tool and tool_name == "get_user_info_by_name" and identifier:
                # Execute tool locally
                print(f"[NORMAL] Executing tool {tool_name} with identifier={identifier}")
                tool_result_text = ""
                try:
                    tool_result_text = get_user_info_by_name(identifier)
                except Exception as e:
                    tool_result_text = f"Error executing tool: {e}"
                # Build final user-facing response via LLM with tool result included
                bank_agent_instruction = SystemMessage(content="""
You are a helpful, professional customer care agent for Vaani-AI. The user requested transaction information.
Use the retrieved transaction data below to craft a warm, concise response (1-2 short paragraphs). Do NOT mention tools or internal processes.
If data is missing, say you could not find it and ask a follow-up question.
""")
                tool_message = SystemMessage(content=f"TRANSACTION_DATA: {tool_result_text}")
                final_prompt = [bank_agent_instruction, tool_message] + messages[-3:]
                final_resp = llm.invoke(final_prompt)
                if not isinstance(final_resp, AIMessage):
                    final_resp = AIMessage(content=str(getattr(final_resp, "content", final_resp)))
                return {"messages": messages + [final_resp], "skip_options": True}
            else:
                # No tool call - treat as normal short reply
                concise_instruction = SystemMessage(content="CRITICAL: Reply in at most 2 sentences. Be friendly and ask one short follow-up question.")
                response = llm.invoke([concise_instruction] + messages[-3:])
                if not isinstance(response, AIMessage):
                    response = AIMessage(content=str(getattr(response, "content", response)))
        else:
            # Non-transaction: concise reply
            concise_instruction = SystemMessage(content="CRITICAL: Reply in at most 2 sentences. Be friendly and ask one short follow-up question.")
            response = llm.invoke([concise_instruction] + messages[-3:])
            if not isinstance(response, AIMessage):
                response = AIMessage(content=str(getattr(response, "content", response)))
    except Exception as e:
        print(f"[NORMAL] Error invoking LLM: {e}")
        return {"messages": messages + [AIMessage(content="Sorry, I am having trouble responding right now.")]}

    return {"messages": messages + [response]}

# Transactions node (explicit domain)
def transactions_node(state: MessagesState):
    print("[TRANSACTIONS] Processing transactions domain")
    messages = state.get("messages", [])
    # Extract identifier heuristically (e.g., digits or last token)
    identifier = None
    # simple regex to find transaction id like TXN123 or long numbers
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            found = re.search(r"(txn[:\s\-]*\w+|transaction[:\s\-]*\w+|[A-Za-z0-9\-]{8,})", msg.content, re.IGNORECASE)
            if found:
                identifier = found.group(0)
                break
    # fallback: ask clarifying question
    if not identifier:
        ask = AIMessage(content="Could you share the transaction ID, or the amount and approximate date so I can look it up?")
        return {"messages": messages + [ask]}

    # Call tool directly
    try:
        result = get_user_info_by_name(identifier)
    except Exception as e:
        result = f"Error fetching transaction: {e}"

    bank_agent_instruction = SystemMessage(content="""
You are a helpful, professional customer care agent for Vaani-AI. The user requested transaction information.
Use the retrieved transaction data below to craft a warm, concise response (1-2 short paragraphs). Do NOT mention tools or internal processes.
If data is missing, say you could not find it and ask a follow-up question.
""")
    tool_message = SystemMessage(content=f"TRANSACTION_DATA: {result}")
    final_prompt = [bank_agent_instruction, tool_message] + messages[-3:]
    final_resp = llm.invoke(final_prompt)
    if not isinstance(final_resp, AIMessage):
        final_resp = AIMessage(content=str(getattr(final_resp, "content", final_resp)))
    return {"messages": messages + [final_resp], "skip_options": True}

# Other domain nodes left mostly unchanged but ensure llm.invoke returns AIMessage
def personal_loan_node(state: MessagesState):
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    prompt.append(SystemMessage(content=personal_loan_system_prompt))
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    if not isinstance(response, AIMessage):
        response = AIMessage(content=str(getattr(response, "content", response)))
    return {"messages": messages + [response]}

def bank_opening_node(state: MessagesState):
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    prompt.append(SystemMessage(content=bank_opening_system_prompt))
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    if not isinstance(response, AIMessage):
        response = AIMessage(content=str(getattr(response, "content", response)))
    return {"messages": messages + [response]}

def life_insurance_node(state: MessagesState):
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    prompt.append(SystemMessage(content=life_insurance_system_prompt))
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    if not isinstance(response, AIMessage):
        response = AIMessage(content=str(getattr(response, "content", response)))
    return {"messages": messages + [response]}

def vehicle_insurance_node(state: MessagesState):
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    prompt.append(SystemMessage(content=vehicle_insurance_system_prompt))
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    if not isinstance(response, AIMessage):
        response = AIMessage(content=str(getattr(response, "content", response)))
    return {"messages": messages + [response]}

# Terminate & summarize nodes (kept same)
def terminate_node(state: MessagesState):
    state["done"] = True
    return {"messages": state.get("messages", [])}

def summarize_node(state: MessagesState):
    if not state.get("done", False):
        return {"messages": state["messages"]}
    sid = state["session_id"]
    prev = state.get("memory_context", "")
    msgs = state.get("messages", [])
    ch = state["ch_client"]
    new_sum = summarize_session(sid, prev, msgs, llm, ch)
    state["memory_context"] = new_sum
    # persist
    ch.command(
        """
        ALTER TABLE vani_sessions
        UPDATE
            history        = {new_sum:String},
            messages       = [],
            last_active_at = now()
        WHERE session_id = {uid:String}
        """,
        parameters={"new_sum": new_sum, "uid": sid}
    )
    return {"messages": []}

# Build graph
graph = StateGraph(AgentState)

graph.add_node("system_context", system_context_node)
graph.add_node("guidelines_context", guidelines_context_node)
graph.add_node("tools_prompt", tools_use_prompt)
graph.add_node("memory_context", memory_context_node)

graph.add_node("router", router_node)
graph.add_node("normal", normal_node)
graph.add_node("personal_loan", personal_loan_node)
graph.add_node("bank_opening", bank_opening_node)
graph.add_node("life_insurance", life_insurance_node)
graph.add_node("vehicle_insurance", vehicle_insurance_node)
graph.add_node("transactions", transactions_node)

graph.add_edge(START, "system_context")
graph.add_edge("system_context", "guidelines_context")
graph.add_edge("guidelines_context", "tools_prompt")
graph.add_edge("tools_prompt", "memory_context")
graph.add_edge("memory_context", "router")

graph.add_conditional_edges(
    "router",
    lambda state: state.get("router_decision", "general"),
    {
        "personal_loan": "personal_loan",
        "bank_opening": "bank_opening",
        "life_insurance": "life_insurance",
        "vehicle_insurance": "vehicle_insurance",
        "transactions": "transactions",
        "general": "normal",
    }
)

graph.add_edge("normal", END)
graph.add_edge("personal_loan", END)
graph.add_edge("bank_opening", END)
graph.add_edge("life_insurance", END)
graph.add_edge("vehicle_insurance", END)
graph.add_edge("transactions", END)

graph = graph.compile()

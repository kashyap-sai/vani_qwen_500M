from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from typing import TypedDict, Annotated, Any, List, Dict
from langgraph.graph.message import add_messages
from langgraph.graph import START, StateGraph, MessagesState, END
from tools import get_user_info_by_name, ch_client as tools_ch_client
from datetime import datetime
import os
import json
import re
from dotenv import load_dotenv
from langchain.schema import AIMessage as LC_AIMessage, HumanMessage as LC_HumanMessage, SystemMessage as LC_SystemMessage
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
import requests
import json
import time
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)

# ---------------------------
# Config (from your choices)
# ---------------------------
STREAMING_ENABLED = True   
TONE = "B"                 # Tone B: empathetic & conversational
LLM_TIMEOUT = float(os.getenv("LOCAL_LLM_TIMEOUT", "15.0"))
LOCAL_LLM_ENDPOINT = os.getenv("LOCAL_LLM_ENDPOINT", "http://27.111.72.55:1603/chat")
# ---------------------------

class LocalLLMResponse:
    def __init__(self, content: str, tool_calls: List[Dict] = None):
        self.content = content or ""
        self.tool_calls = tool_calls or []

    def to_ai_message(self):
        return LC_AIMessage(content=self.content)

class LocalChatModel:
    """Simple wrapper to call a local Qwen-based chat server."""
    def __init__(self, endpoint: str, timeout: float = 10.0):
        self.endpoint = endpoint
        self.timeout = timeout
        self.tools = []

    def bind_tools(self, tools):
        """Attach callable tools (for later use)."""
        self.tools = tools
        return self

    def _messages_to_payload(self, messages: List[Any]):
        chat_messages = []
        for msg in messages:
            content = getattr(msg, "content", str(msg))
            role = "user"

            if isinstance(msg, SystemMessage) or isinstance(msg, LC_SystemMessage):
                role = "system"
            elif isinstance(msg, AIMessage) or isinstance(msg, LC_AIMessage):
                role = "assistant"
            elif isinstance(msg, HumanMessage) or isinstance(msg, LC_HumanMessage):
                role = "user"
            chat_messages.append({"role": role, "content": content})
        return {"messages": chat_messages}

    def invoke(self, messages: List[Any]) -> LocalLLMResponse:
        """
        Call the local model synchronously.
        Expects JSON:
          { "response": "...", "tool_calls": [...] }
        """
        payload = self._messages_to_payload(messages)
        # Attach tool descriptions so the model can suggest tool usage
        payload["tools"] = [
            {
                "name": "get_user_info_by_name",
                "description": "Look up transaction details using ID, merchant, date, or amount. Return structured JSON when possible.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "identifier": {"type": "string"}
                    },
                    "required": ["identifier"]
                }
            }
        ]
        payload["tool_choice"] = "auto"

        try:
            resp = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            result = resp.json()
            logging.info(f"[LOCAL LLM RAW OUTPUT] {json.dumps(result, indent=2)}")
            reply = result.get("response", "")
            tool_calls = result.get("tool_calls", []) or []
            return LocalLLMResponse(content=reply, tool_calls=tool_calls)
        except Exception as e:
            logging.error(f"[LocalChatModel] invoke error: {e}", exc_info=True)
            return LocalLLMResponse(content="Sorry, I couldn't reach the model server right now.", tool_calls=[])

    def stream_invoke(self, messages: List[Any]):
        """
        Try streaming from the local server. If server does not support streaming, this yields a single chunk.
        This implementation calls the non-streaming endpoint and yields once (fallback).
        If your server exposes an SSE/stream endpoint, replace with actual streaming logic.
        """
        # Fallback simple implementation: call invoke() and yield the whole text as single chunk
        full = self.invoke(messages)
        yield full.content

# Initialize LLM
llm = LocalChatModel(endpoint=LOCAL_LLM_ENDPOINT, timeout=LLM_TIMEOUT)
tools = [get_user_info_by_name]
llm_with_tools = llm.bind_tools(tools)

current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
guidelines_context_chunk = get_guidelines_context()
system_context_chunk = system_context.format(current_time=current_time)

#======================================================================================================
# Custom state
class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    router_decision: str
    normal: bool
    personal_loan: bool
    bank_opening: bool
    life_insurance: bool
    vehicle_insurance: bool
    transactions: bool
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
        logging.debug("[MEMORY_CONTEXT] No memory context available")
    return {"messages": state.get("messages", [])}

#======================================================================================================
def dynamic_router(state: MessagesState) -> str:
    """
    LLM-only router: ask the LLM to classify into exactly one domain:
    'transactions', 'personal_loan', 'bank_opening', 'life_insurance', 'vehicle_insurance', 'normal'
    Returns the domain string (lowercase). Falls back to 'normal' on error.
    """
    user_msg = ""
    if state.get("messages"):
        for m in reversed(state["messages"]):
            if isinstance(m, HumanMessage) or isinstance(m, LC_HumanMessage):
                user_msg = m.content
                break
            elif isinstance(m, str):
                user_msg = m
                break
    #user messge extraction done
    if not user_msg:
        return "normal"
        
    allowed = {
            "transactions",
            "personal_loan",
            "bank_opening",
            "life_insurance",
            "vehicle_insurance",
            "normal"
        }
    classification_prompt = SystemMessage(content=(
        "we need to choose a domain based on the user message. "
        "Classify the user message into exactly one domain from Domains: transactions, personal_loan, bank_opening, life_insurance, vehicle_insurance, normal\n\n "
        "Reply with ONLY the domain name (one word) according to the user message.\n\n"
    ))

    try:
        resp = llm.invoke([
            classification_prompt,
            HumanMessage(content=user_msg)
        ])
        decision = resp.content.strip().lower().split()[0] if resp.content else ""

        if decision in allowed:
            logging.info(f"[ROUTER] LLM decided: {decision}")
            return decision
        else:
            logging.info(f"[ROUTER] Unexpected token '{decision}', fallback to normal")

    except Exception as e:
        logging.error(f"[ROUTER] Classification failed: {e}", exc_info=True)


    return "normal"

def router_node(state: MessagesState):
    decision = dynamic_router(state)
    logging.info(f"[ROUTER NODE] Routed to: {decision}")
    return {"router_decision": decision}

def get_message_role(msg):
    for attr in ['role', '_role', 'type']:
        if hasattr(msg, attr):
            return getattr(msg, attr)
    return 'unknown'

# ---------------------------
# Helper: parse tool output into structured JSON (robust)
# ---------------------------
def parse_tool_output_to_json(raw_output: str) -> Dict[str, Any]:
    """
    Try to parse tool output into a structured dict.
    Accepts:
      - valid JSON string
      - simple "Key : Value" lines
      - fallback: attempt regex extraction for common fields
    """
    if not raw_output:
        return {}

    # 1) direct JSON
    try:
        parsed = json.loads(raw_output)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # 2) key: value lines
    data = {}
    for line in raw_output.splitlines():
        if ":" in line:
            parts = line.split(":", 1)
            k = parts[0].strip().lower().replace(" ", "_")
            v = parts[1].strip()
            # try to coerce numbers
            if re.match(r"^[\d,]+(?:\.\d+)?$", v.replace("₹", "").replace(",", "")):
                num = v.replace("₹", "").replace(",", "")
                try:
                    data[k] = float(num) if "." in num else int(num)
                except Exception:
                    data[k] = v
            else:
                data[k] = v

    # 3) if we found some keys, return
    if data:
        # Normalize common names
        mapping = {
            "transaction_id": ["transaction id", "txn", "transaction_id", "txnid", "txn_id"],
            "username": ["username", "user", "name"],
            "amount": ["amount", "amt", "value"],
            "merchant": ["merchant", "merchant_name", "vendor"],
            "timestamp": ["date", "timestamp", "time"],
            "payment_method": ["payment method", "payment_method", "method"],
            "status": ["status", "state"],
            "failure_reason": ["failure reason", "failure_reason", "reason", "failure"]
        }
        normalized = {}
        for std_key, aliases in mapping.items():
            for alias in aliases:
                if alias in data:
                    normalized[std_key] = data[alias]
                    break
        # also copy over any other keys not matched
        for k, v in data.items():
            if k not in normalized:
                normalized[k] = v
        return normalized

    # 4) Regex fallback (very coarse)
    match = re.search(r"(TXN|txn|transaction)\s*[:#]?\s*(\w+)", raw_output, re.IGNORECASE)
    json_out = {}
    if match:
        json_out["transaction_id"] = match.group(2)
    amt = re.search(r"([\₹]?\s?\d{1,3}(?:[,\d{3}]+)?(?:\.\d+)?)", raw_output)
    if amt:
        json_out["amount"] = amt.group(1)
    merchant = re.search(r"merchant\s*[:\-]?\s*([A-Za-z0-9 &\-]+)", raw_output, re.IGNORECASE)
    if merchant:
        json_out["merchant"] = merchant.group(1).strip()
    status = "Failure" if re.search(r"fail|failed|declined", raw_output, re.IGNORECASE) else None
    if status:
        json_out["status"] = status

    return json_out

def transactions_node(state: MessagesState):

    logging.info("[TRANSACTIONS] Processing transaction related request")

    # --- Normalize Messages ---
    raw = state.get("messages", [])
    messages = []
    for m in raw:
        if isinstance(m, (HumanMessage, AIMessage, SystemMessage, LC_HumanMessage, LC_AIMessage, LC_SystemMessage)):
            messages.append(m)
        else:
            messages.append(HumanMessage(content=str(m)))
    state["messages"] = messages

    # --- Define Context System Prompt ---
    TRANSACTION_NODE_SYSTEM = SystemMessage(content="""
    You are in TRANSACTION LOOKUP MODE.

    CRITICAL RULES:
    - Always extract exact transaction identifiers (e.g., TXN0012, txn id, merchant, amount, or date).
    - Always call the tool: get_user_info_by_name(identifier: string)
    - Do not confirm with the user before calling tools.
    - Do not paraphrase identifiers — use them exactly.
    - Respond with clear and natural language after receiving tool results.
    """)

    full_messages = [TRANSACTION_NODE_SYSTEM]
    for k in ["system_context", "guidelines_context", "tools_prompts", "memory_context_msg"]:
        if state.get(k):
            full_messages.append(state[k])
    full_messages += messages[-6:]

    try:
        # --- Ask LLM for Tool Calls ---
        llm_response = llm_with_tools.invoke(full_messages)
        llm_content = getattr(llm_response, "content", "") or ""
        tool_calls = getattr(llm_response, "tool_calls", []) or []

        logging.info(f"[TRANSACTIONS] LLM content: {llm_content}")

        # --- Handle case: tool_calls missing, JSON embedded in content ---
        if not tool_calls and isinstance(llm_content, str):
            match = re.search(r'\{.*"tool_calls".*\}', llm_content)
            if match:
                try:
                    parsed_json = json.loads(match.group(0))
                    tool_calls = parsed_json.get("tool_calls", [])
                    logging.info(f"[TRANSACTIONS] Extracted tool_calls from text: {tool_calls}")
                except Exception as e:
                    logging.warning(f"[TRANSACTIONS] Failed to parse embedded JSON: {e}")

        # --- Fallback: regex search for TXN IDs if still empty ---
        if not tool_calls:
            txn_match = re.search(r'\bTXN\d+\b', llm_content)
            if txn_match:
                identifier = txn_match.group(0)
                tool_calls = [{"name": "get_user_info_by_name", "args": {"identifier": identifier}}]
                logging.info(f"[TRANSACTIONS] Reconstructed tool_calls with identifier {identifier}")

        executed_tool_calls = []
        tool_results_parsed = []

        # --- Execute the detected tool calls ---
        for tcall in tool_calls:
            if isinstance(tcall, dict):
                name = tcall.get("name")
                args = tcall.get("args", {}) or {}
                identifier = args.get("identifier", "").strip()
            elif isinstance(tcall, str):
                name = tcall
                identifier = ""
                # fallback extraction
                match = re.search(r'\bTXN\d+\b', state["messages"][-1].content)
                identifier = match.group(0) if match else ""
            else:
                continue

            if name == "get_user_info_by_name" and identifier:
                logging.info(f"[TRANSACTIONS] Executing tool get_user_info_by_name({identifier})")
                raw_tool_output = get_user_info_by_name(identifier)
                tool_results_parsed.append(raw_tool_output)
                executed_tool_calls.append({"name": name, "args": {"identifier": identifier}})

        # --- Generate LLM-driven Summary ---
        if tool_results_parsed:
            combined_results = "\n\n".join(tool_results_parsed)
            multi_result_prompt = HumanMessage(content=(
                "You received transaction details fetched from the database:\n\n"
                f"{combined_results}\n\n"
                "If there are multiple transactions, either:\n"
                "- Summarize briefly which one seems most relevant (based on matching identifiers or recency), OR\n"
                "- Ask the user politely which transaction they meant.\n\n"
                "Then, produce ONE clear, empathetic sentence describing the key details "
                "(transaction id, amount, merchant, and status). Avoid raw JSON or technical text."
            ))

            resp = llm.invoke([multi_result_prompt])
            final_text = getattr(resp, "content", "").strip()
            logging.info("[TRANSACTIONS] Final LLM-driven summary generated.")
            return {
                "messages": messages + [AIMessage(content=final_text)],
                "skip_options": True
            }

        # --- Fallback: No Results Found ---
        fallback_text = (
            "I couldn’t find any matching transaction details. "
            "Could you please share your transaction ID, date, or merchant name?"
        )
        return {"messages": messages + [AIMessage(content=fallback_text)], "skip_options": True}

    except Exception as e:
        logging.error(f"[TRANSACTIONS] Crash: {e}", exc_info=True)
        return {
            "messages": messages + [AIMessage(content="Error fetching transaction data. Please try again later.")],
            "tool_calls": []
        }

def normal_node(state: MessagesState):
    logging.info("[NORMAL] Entered normal domain")
    raw = state.get("messages", [])

    messages = []
    for m in raw:
        if isinstance(m, (HumanMessage, AIMessage, SystemMessage, LC_HumanMessage, LC_AIMessage, LC_SystemMessage)):
            messages.append(m)
        
        else:
            messages.append(HumanMessage(content=str(m)))

        # print(messages)

    state["messages"] = messages

    # Build the "context stack" for the model call
    full_messages = []
    for k in ["system_context", "guidelines_context", "tools_prompts", "memory_context_msg"]:
        if state.get(k):
            full_messages.append(state[k])
    # keep last few chat messages for efficiency
    full_messages += messages[-4:]

    try:
        concise_prompt = (
            "You are a helpful AI assistant.\n"
            "Respond in a friendly way using at most 2 sentences.\n"
            "Always ask one short follow-up question."
        )
        # Use streaming if enabled for better responsiveness (assembled to final_text)
        if STREAMING_ENABLED:
            assembled = ""
            for chunk in llm.stream_invoke([SystemMessage(content=concise_prompt)] + messages[-3:]):
                assembled += chunk
            final_text = assembled.strip()
        else:
            response = llm.invoke([SystemMessage(content=concise_prompt)] + messages[-3:])
            final_text = getattr(response, "content", str(response))

        return {"messages": messages + [AIMessage(content=final_text)]}
    except Exception as e:
        logging.error(f"[NORMAL] Crash: {e}", exc_info=True)
        return {
            "messages": messages + [AIMessage(content="Sorry, something went wrong. Please try again.")],
            "tool_calls": []
        }

# ---------------------------
# Other domain nodes (use local LLM)
# ---------------------------
def personal_loan_node(state: MessagesState):
    logging.info("[PERSONAL_LOAN] Processing personal loan request")
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    personal_loan_context_msg = SystemMessage(content=personal_loan_system_prompt)
    prompt.append(personal_loan_context_msg)
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    # LocalLLMResponse -> convert to AIMessage
    final = response.content if isinstance(response, LocalLLMResponse) else getattr(response, "content", str(response))
    return {"messages": messages + [AIMessage(content=final)]}

def bank_opening_node(state: MessagesState):
    logging.info("[BANK_OPENING] Processing bank opening request")
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    bank_opening_context_msg = SystemMessage(content=bank_opening_system_prompt)
    prompt.append(bank_opening_context_msg)
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    final = response.content if isinstance(response, LocalLLMResponse) else getattr(response, "content", str(response))
    return {"messages": messages + [AIMessage(content=final)]}

def life_insurance_node(state: MessagesState):
    logging.info("[LIFE_INSURANCE] Processing life insurance request")
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    life_insurance_context_msg = SystemMessage(content=life_insurance_system_prompt)
    prompt.append(life_insurance_context_msg)
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    final = response.content if isinstance(response, LocalLLMResponse) else getattr(response, "content", str(response))
    return {"messages": messages + [AIMessage(content=final)]}

def vehicle_insurance_node(state: MessagesState):
    logging.info("[VEHICLE_INSURANCE] Processing vehicle insurance request")
    messages = state.get("messages", [])
    prompt = []
    if state.get("system_context"):
        prompt.append(state["system_context"])
    if state.get("guidelines_context"):
        prompt.append(state["guidelines_context"])
    vehicle_insurance_context_msg = SystemMessage(content=vehicle_insurance_system_prompt)
    prompt.append(vehicle_insurance_context_msg)
    if state.get("memory_context_msg"):
        prompt.append(state["memory_context_msg"])
    response = llm.invoke(prompt + messages)
    final = response.content if isinstance(response, LocalLLMResponse) else getattr(response, "content", str(response))
    return {"messages": messages + [AIMessage(content=final)]}

# ---------------------------
# Terminate / Summarize
# ---------------------------
def terminate_node(state: MessagesState):
    logging.info("[TERMINATE] User requested session termination")
    state["done"] = True
    return {"messages": state.get("messages", [])}

def summarize_node(state: MessagesState):
    if not state.get("done", False):
        return {"messages": state["messages"]}
    sid    = state["session_id"]
    prev   = state.get("memory_context", "")
    msgs   = state.get("messages", [])
    ch     = state["ch_client"]
    new_sum = summarize_session(sid, prev, msgs, llm, ch)
    state["memory_context"] = new_sum
    try:
        ch.command(
            """
            ALTER TABLE vani_sessions
            UPDATE
                history = {new_sum:String},
                messages = [],
                last_active_at = now()
            WHERE session_id = {uid:String}
            """,
            parameters={"new_sum": new_sum, "uid": sid}
        )
    except Exception as e:
        logging.error(f"[summarize_node] Error persisting summary: {e}")
    return {"messages": []}

# ---------------------------
# Build graph
# ---------------------------
def make_router_condition(target: str):
    def condition(state: MessagesState):
        return state.get("router_decision") == target
    return condition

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
graph.add_node("summarize", summarize_node)
graph.add_node("terminate", terminate_node)

graph.add_edge(START, "system_context")
graph.add_edge("system_context", "guidelines_context")
graph.add_edge("guidelines_context", "tools_prompt")
graph.add_edge("tools_prompt", "memory_context")
graph.add_edge("memory_context", "router")

graph.add_conditional_edges(
    "router",
    lambda state: state.get("router_decision", "normal"),
    {
        "normal": "normal",
        "personal_loan": "personal_loan",
        "bank_opening": "bank_opening",
        "life_insurance": "life_insurance",
        "vehicle_insurance": "vehicle_insurance",
        "transactions": "transactions"
    }
)

graph.add_edge("normal", END)
graph.add_edge("personal_loan", END)
graph.add_edge("bank_opening", END)
graph.add_edge("life_insurance", END)
graph.add_edge("vehicle_insurance", END)
graph.add_edge("transactions", END)
graph.add_edge("summarize", END)

graph = graph.compile()

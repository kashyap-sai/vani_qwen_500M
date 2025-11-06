from langchain_core.messages import SystemMessage, HumanMessage
from typing import List

def summarize_session(
    session_id: str,
    previous_history: str,
    messages: List,
    llm,
    ch_client
) -> str:
    """
    Summarize a chat session into ~500-token bullet points.
    Updates vani_sessions.history in ClickHouse.
    """
    # 1) Build transcript string
    lines = []
    for msg in messages:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    transcript = "\n".join(lines)

    # 2) Create summarization prompt
    prompt = (
        "You are a session summarizer.  "
        "Here is the previous summary \n"
        f"{previous_history or '(none)'}\n\n"
        "And here is the new conversation:\n"
        f"{transcript}\n\n"
        "Produce an updated paragraph summary (approx 130 words) "
        "highlighting only key facts, decisions, and next steps. Ignore greetings or incorrect info."
    )

    system_msg = SystemMessage(content="Summarize customer-care chat sessions into a paragraph of 150 words")
    user_msg = HumanMessage(content=prompt)
    response = llm.invoke([system_msg, user_msg])
    new_summary = response.content.strip()

    print("LLM summary response:", new_summary)
    print("Updating session:", session_id)

    # 3) Persist summary back to ClickHouse
    update_sql = """
    ALTER TABLE vani_sessions UPDATE history = {new_summary:String} WHERE session_id = {uid:String}
    """
    ch_client.command(update_sql, parameters={
        "new_summary": new_summary,
        "uid": session_id
    })

    print("Summary update complete.")
    return new_summary


from agent_trail import graph  # import the LangGraph instance
from langchain.schema import HumanMessage

# Simulate a user asking about a transaction
user_input = "Can you check status for TXN0012?"

result_stream = graph.invoke({"messages": [HumanMessage(content=user_input)]})

print("\n===== FINAL RESPONSE =====")
for m in result_stream["messages"]:
    if hasattr(m, 'content'):
        print(m.content)

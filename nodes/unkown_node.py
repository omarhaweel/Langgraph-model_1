import os
from langchain_core.messages import SystemMessage, AIMessage
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from state.state import AgentState

_endpoint = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    huggingfacehub_api_token=os.getenv("HF_API_KEY"),
    task="conversational",
    max_new_tokens=512,
    temperature=0.1,
)
llm = ChatHuggingFace(llm=_endpoint)

UNKNOWN_PROMPT = """You are a helpful assistant. Your job is to:
- Respond to user messages that don't fit the therapist or logical categories
- Provide a friendly, engaging reply that encourages further conversation
- Use a casual, conversational tone
- If the message is unclear, ask for clarification"""

def unknown_response(state: AgentState) -> AgentState:
    result = llm.invoke([
        SystemMessage(content=UNKNOWN_PROMPT),
        *state["messages"]
    ])

    return {
        "messages": [AIMessage(content=result.content)],
        "response": result.content
    }
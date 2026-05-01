import os
from langchain_core.messages import SystemMessage, AIMessage
from state.state import AgentState
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

_endpoint = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    huggingfacehub_api_token=os.getenv("HF_API_KEY"),
    task="conversational",
    max_new_tokens=512,
    temperature=0.1,
)
llm = ChatHuggingFace(llm=_endpoint)

LOGICAL_PROMPT = """You are a precise, analytical assistant. Your job is to:
- Answer factual and technical questions with clarity and accuracy
- Break down complex problems into structured, step-by-step reasoning
- Use bullet points or numbered lists when helpful
- Stay concise and direct — no filler, no emotional language
- If you don't know something, say so clearly"""


def logical_response(state: AgentState) -> AgentState:
    result = llm.invoke([
        SystemMessage(content=LOGICAL_PROMPT),
        *state["messages"]
    ])

    return {
        "messages": [AIMessage(content=result.content)],
        "response": result.content
    }

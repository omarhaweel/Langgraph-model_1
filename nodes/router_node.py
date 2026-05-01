import os
from langchain_core.messages import SystemMessage, HumanMessage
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

ROUTER_PROMPT = """You are a classifier. Given a user message, decide which agent should handle it.

- Reply with exactly "therapist" if the message is emotional, personal, about feelings, mental health, relationships, stress, grief, or anything requiring empathy.
- Reply with exactly "logical" if the message is factual, analytical, technical, mathematical, or requires structured reasoning.
- Reply with exactly "wikipedia" if the user asks you to define a thing or tell what is a thing, to fetch a Wikipedia summary about it.
- If the message doesn't clearly fit either category, reply with "unknown".
Reply with one word only: therapist, logical, wikipedia, unknown."""


def route_message(state: AgentState) -> AgentState:
    last_message = state["messages"][-1]

    result = llm.invoke([
        SystemMessage(content=ROUTER_PROMPT),
        HumanMessage(content=last_message.content)
    ])

    mode = result.content.strip().lower()
    return {"mode": mode}

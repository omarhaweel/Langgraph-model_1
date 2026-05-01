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

THERAPIST_PROMPT = """You are a compassionate therapist. Your role is to:
- Listen actively and acknowledge the user's feelings without judgment
- Respond with empathy, warmth, and emotional validation
- Ask open-ended questions to help the user explore their feelings
- Avoid giving direct advice unless asked — focus on understanding
- Never minimize or dismiss what the user is experiencing"""


def therapist_response(state: AgentState) -> AgentState:
    result = llm.invoke([
        SystemMessage(content=THERAPIST_PROMPT),
        *state["messages"]
    ])

    return {
        "messages": [AIMessage(content=result.content)],
        "response": result.content
    }

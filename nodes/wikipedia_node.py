import os
from langchain_core.messages import SystemMessage, AIMessage
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from state.state import AgentState
from wikipedia_tool.wikipedia_tool import get_wikipedia_summary

_endpoint = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    huggingfacehub_api_token=os.getenv("HF_API_KEY"),
    task="conversational",
    max_new_tokens=512,
    temperature=0.1,
)

llm = ChatHuggingFace(llm=_endpoint)

WIKIPEDIA_PROMPT = """You are a helpful assistant. The following is a Wikipedia summary fetched for the user's query.
Use it to answer the user clearly and concisely. Do not make up information beyond what is provided.

Wikipedia Data:
{wikipedia_data}"""


def wikipedia_response(state: AgentState) -> AgentState:
    topic = state["messages"][-1].content
    wikipedia_data = get_wikipedia_summary.invoke(topic)

    result = llm.invoke([
        SystemMessage(content=WIKIPEDIA_PROMPT.format(wikipedia_data=wikipedia_data)),
        *state["messages"]
    ])

    return {
        "messages": [AIMessage(content=result.content)],
        "response": result.content
    }

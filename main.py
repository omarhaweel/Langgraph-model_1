from dotenv import load_dotenv
load_dotenv()

from nodes.unkown_node import unknown_response
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
from nodes.router_node import route_message
from nodes.therapist_node import therapist_response
from nodes.logical_node import logical_response
from state.state import AgentState
from nodes.wikipedia_node import wikipedia_response


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", route_message)
    graph.add_node("therapist", therapist_response)
    graph.add_node("logical", logical_response)
    graph.add_node("wikipedia", wikipedia_response)
    graph.add_node("unknown", unknown_response)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        lambda state: state["mode"],
        {
            "therapist": "therapist",
            "logical": "logical",
            "wikipedia": "wikipedia",
            "unknown": "unknown"
        }
    )

    graph.add_edge("therapist", END)
    graph.add_edge("logical", END)
    graph.add_edge("wikipedia", END)
    graph.add_edge("unknown", END)

    return graph.compile()


def main():
    app = build_graph()
    state = {"messages": [], "mode": "unknown", "response": ""}

    print("Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break

        state["messages"].append(HumanMessage(content=user_input))
        result = app.invoke(state)
        state = result

        print(f"[{result['mode'].upper()}] Agent: {result['response']}\n")


if __name__ == "__main__":
    main()

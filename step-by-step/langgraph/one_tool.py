"""LangGraph, level 3: one agent with one tool. Change the answer without running the tool again."""

import os

from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage
from langchain.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from contextplay import Edit, Experiment

TIMES = {"orbit": "Orbit opens at 10:30 in Hall B."}


@tool
def get_opening_time(exhibit: str) -> str:
    """Return today's opening time and hall for one exhibit."""
    print(f"  tool: get_opening_time({exhibit})")
    return TIMES.get(exhibit.lower(), "No exhibit has that name.")


TOOLS = [get_opening_time]
model = init_chat_model(os.environ.get("MODEL", "anthropic:claude-opus-5-6")).bind_tools(TOOLS)

INSTRUCTION = "You run a museum help desk. Look up times with your tool. Reply in one sentence."
RELEASE = {"desk": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    return [{"role": "system", "content": recipe["instruction"]}, *inputs]


def infer(step, request):
    return model.invoke(request)


def workflow(question, invoke):
    def desk(state):
        return {"messages": [invoke("desk", state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("desk", desk)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "desk")
    graph.add_conditional_edges("desk", tools_condition)
    graph.add_edge("tools", "desk")
    state = graph.compile().invoke({"messages": [{"role": "user", "content": question}]})
    return state["messages"][-1].text


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open today?")["candidate"]
print("app       ", first["result"])


def plain(messages):
    """Keep what each turn said and which tools it called. Drop the hidden reasoning."""
    return [
        AIMessage(turn.text, tool_calls=turn.tool_calls) if isinstance(turn, AIMessage) else turn
        for turn in messages
    ]


last_call = first["calls"][-1]
saved = {"step": "desk", "inputs": plain(last_call["inputs"])}
edit = Edit("desk", "instruction", INSTRUCTION + " Name the hall before the time.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result'].text}")

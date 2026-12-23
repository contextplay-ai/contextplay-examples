"""Deep Agents, level 3: one agent, one tool. Change the answer without running the tool again."""

import os

from deepagents import create_deep_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage
from langchain.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool

from contextplay import Edit, Experiment

TIMES = {"orbit": "Orbit opens at 10:30 in Hall B."}


@tool
def get_opening_time(exhibit: str) -> str:
    """Return today's opening time and hall for one exhibit."""
    print(f"  tool: get_opening_time({exhibit})")
    return TIMES.get(exhibit.lower(), "No exhibit has that name.")


model = init_chat_model(os.environ.get("MODEL", "anthropic:claude-opus-5-6"))

INSTRUCTION = "You run a museum help desk. Look up times with your tool. Reply in one sentence."
RELEASE = {"desk": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    system = {"role": "system", "content": recipe["instruction"]}
    return {"messages": [system, *inputs["messages"]], "tools": inputs["tools"]}


def infer(step, request):
    return model.bind_tools(request["tools"]).invoke(request["messages"])


def workflow(question, invoke):
    @wrap_model_call
    def through_contextplay(request, handler):
        tools = [convert_to_openai_tool(each) for each in request.tools]
        return invoke("desk", {"messages": request.messages, "tools": tools})

    agent = create_deep_agent(model, [get_opening_time], middleware=[through_contextplay])
    state = agent.invoke({"messages": [{"role": "user", "content": question}]})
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


last_call = first["calls"][-1]["inputs"]
saved = {"step": "desk", "inputs": {**last_call, "messages": plain(last_call["messages"])}}
edit = Edit("desk", "instruction", INSTRUCTION + " Name the hall before the time.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result'].text}")

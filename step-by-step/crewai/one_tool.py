"""CrewAI, level 3: one agent with one tool. Change the answer without running the tool again."""

import logging
import os
from typing import Any

from crewai import LLM, Agent, BaseLLM, Crew, Task
from crewai.tools import tool

from contextplay import Edit, Experiment

TIMES = {"orbit": "Orbit opens at 10:30 in Hall B."}


@tool
def get_opening_time(exhibit: str) -> str:
    """Return today's opening time and hall for one exhibit."""
    print(f"  tool: get_opening_time({exhibit})")
    return TIMES.get(exhibit.lower(), "No exhibit has that name.")


logging.getLogger("crewai").setLevel(logging.ERROR)  # hide its notes about token counting
# GPT-6 needs OpenAI's Responses API for tools. Claude ignores this setting.
llm = LLM(model=os.environ.get("MODEL", "anthropic/claude-opus-5-6"), api="responses")

INSTRUCTION = "Look up times with your tool. Reply in one sentence."
RELEASE = {"desk": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    system, *turns = inputs["messages"]
    system["content"] += "\n\n" + recipe["instruction"]
    return {"messages": [system, *turns], "tools": inputs["tools"]}


def infer(step, request):
    return llm.call(request["messages"], tools=request["tools"])


class ThroughContextPlay(BaseLLM):
    """The model that CrewAI sees. It hands every call to ContextPlay."""

    step: str
    invoke: Any
    context_window_size: int = 200_000  # without it CrewAI assumes 4096 and cuts long tool results

    def supports_function_calling(self):  # without it CrewAI describes tools in the prompt text
        return True

    def call(self, messages, tools=None, **_):
        return self.invoke(self.step, {"messages": messages, "tools": tools})


def workflow(question, invoke):
    desk = Agent(
        role="Museum help desk",
        goal="Answer the visitor's question",
        backstory="You work at the front desk.",
        tools=[get_opening_time],
        llm=ThroughContextPlay(model=llm.model, step="desk", invoke=invoke),
    )
    task = Task(description=question, expected_output="A reply to the visitor", agent=desk)
    return Crew(agents=[desk], tasks=[task]).kickoff().raw


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open today?")["candidate"]
print("app       ", first["result"])

saved = first["calls"][-1]
edit = Edit("desk", "instruction", INSTRUCTION + " Name the hall before the time.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result']}")

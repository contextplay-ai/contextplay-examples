"""CrewAI, level 1: one prompt. Change its instruction and read both answers."""

import logging
import os
from typing import Any

from crewai import LLM, Agent, BaseLLM, Crew, Task

from contextplay import Edit, Experiment

logging.getLogger("crewai").setLevel(logging.ERROR)  # hide its notes about token counting
# GPT-6 needs OpenAI's Responses API for tools. Claude ignores this setting.
llm = LLM(model=os.environ.get("MODEL", "anthropic/claude-opus-5-6"), api="responses")

INSTRUCTION = "Orbit opens at 10:30 in Hall B. Reply in one sentence."
RELEASE = {"reply": {"instruction": INSTRUCTION}}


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
        llm=ThroughContextPlay(model=llm.model, step="reply", invoke=invoke),
    )
    task = Task(description=question, expected_output="A reply to the visitor", agent=desk)
    return Crew(agents=[desk], tasks=[task]).kickoff().raw


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
print("app       ", first["result"])

edit = Edit("reply", "instruction", INSTRUCTION + " Start with 'Today:'.")
saved = first["calls"][0]
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result']}")

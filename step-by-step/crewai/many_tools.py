"""CrewAI, level 4: one agent that reasons over several tools. Compare whole runs."""

import logging
import os
from typing import Any

from crewai import LLM, Agent, BaseLLM, Crew, Task
from crewai.tools import tool

from contextplay import Edit, Experiment

EXHIBITS = {"orbit": "Orbit opens at 10:30 in Hall B."}
PRICES = {"adult": "An adult ticket costs 12 euros.", "child": "A child ticket costs 5 euros."}
BAGS = {"backpack": "Backpacks go in the free lockers by the main entrance."}


@tool
def get_exhibit(name: str) -> str:
    """Return the opening time and hall of one exhibit."""
    return EXHIBITS.get(name.lower(), "No exhibit has that name.")


@tool
def get_ticket_price(visitor: str) -> str:
    """Return the ticket price for one visitor type: adult or child."""
    return PRICES.get(visitor.lower(), "Use adult or child.")


@tool
def get_bag_rule(bag: str) -> str:
    """Return the museum rule for one kind of bag, such as backpack."""
    return BAGS.get(bag.lower(), "Small bags may stay with you.")


logging.getLogger("crewai").setLevel(logging.ERROR)  # hide its notes about token counting
name = os.environ.get("MODEL", "anthropic/claude-opus-5-6")
# Both settings are for OpenAI: GPT-6 needs its Responses API for tools. Claude ignores them.
llm = LLM(model=name, api="responses", reasoning_effort="medium")

INSTRUCTION = "Look up every fact with a tool. Use at most three sentences."
RELEASE = {"planner": {"instruction": INSTRUCTION}}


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
    planner = Agent(
        role="Museum visit planner",
        goal="Answer the visitor's question",
        backstory="You work at the front desk.",
        tools=[get_exhibit, get_ticket_price, get_bag_rule],
        llm=ThroughContextPlay(model=llm.model, step="planner", invoke=invoke),
    )
    task = Task(description=question, expected_output="A reply to the visitor", agent=planner)
    return Crew(agents=[planner], tasks=[task]).kickoff().raw


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("planner", "instruction", INSTRUCTION + " Check the rule for any bag first.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    turns = run["calls"][-1]["inputs"]["messages"]
    tools = [turn["name"] for turn in turns if turn["role"] == "tool"]
    print(f"{arm}: {len(run['calls'])} model calls")
    print("  tools ", ", ".join(tools))
    print("  answer", run["result"])

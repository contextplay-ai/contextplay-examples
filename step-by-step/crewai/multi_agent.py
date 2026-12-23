"""CrewAI, level 5: a team of three agents. Edit one and see the effect on the last."""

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
def get_bag_rule(bag: str) -> str:
    """Return the museum rule for one kind of bag, such as backpack."""
    return BAGS.get(bag.lower(), "Small bags may stay with you.")


@tool
def get_ticket_price(visitor: str) -> str:
    """Return the ticket price for one visitor type: adult or child."""
    return PRICES.get(visitor.lower(), "Use adult or child.")


@tool
def add_up(prices: list[int]) -> int:
    """Add a list of ticket prices in euros."""
    return sum(prices)


TOOLS = {"scout": [get_exhibit, get_bag_rule], "cashier": [get_ticket_price, add_up]}

logging.getLogger("crewai").setLevel(logging.ERROR)  # hide its notes about token counting
name = os.environ.get("MODEL", "anthropic/claude-opus-5-6")
# Both settings are for OpenAI: GPT-6 needs its Responses API for tools. Claude ignores them.
llm = LLM(model=name, api="responses", reasoning_effort="medium")

RELEASE = {
    "scout": {"instruction": "Look up the time, the hall and the bag rule. Use two sentences."},
    "cashier": {"instruction": "Look up each ticket price and add them up. Use one sentence."},
    "host": {"instruction": "Write one friendly reply from the notes. Leave no fact out."},
}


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


def make_agent(step, goal, invoke):
    return Agent(
        role=f"Museum {step}",
        goal=goal,
        backstory="You work at the front desk.",
        tools=TOOLS.get(step, []),
        llm=ThroughContextPlay(model=llm.model, step=step, invoke=invoke),
    )


def workflow(question, invoke):
    scout = make_agent("scout", "Find the facts the visitor needs", invoke)
    cashier = make_agent("cashier", "Work out what the visitor pays", invoke)
    host = make_agent("host", "Answer the visitor's question", invoke)

    facts = Task(description=question, expected_output="The facts", agent=scout)
    price = Task(description=question, expected_output="The price", agent=cashier, context=[])
    reply = Task(
        description=question,
        expected_output="A reply to the visitor",
        agent=host,
        context=[facts, price],
    )
    return Crew(agents=[scout, cashier, host], tasks=[facts, price, reply]).kickoff().raw


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("cashier", "instruction", RELEASE["cashier"]["instruction"] + " Show the sum.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    print(f"{arm}: {len(run['calls'])} model calls")
    for step in RELEASE:
        last = [call for call in run["calls"] if call["step"] == step][-1]
        print(f"  {step:8}{last['response']}")

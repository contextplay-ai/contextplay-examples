"""Use a LangGraph ToolNode to run a structured lookup, then observe the writer."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable
from types import SimpleNamespace
from typing import Protocol

if __name__ == "__main__":
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from contextplay.integrations import Observer
from contextplay.integrations.langgraph import capture_node


class Inputs(Protocol):
    """Values and callbacks supplied for one run."""

    observer: Observer
    invoke: Callable[[str, str], str]
    exhibit: str
    lookup: Callable[[str], str]


class State(TypedDict):
    """The lookup input and the writer's text handoff."""

    text: str


async def lookup_node(lesson: Inputs, exhibit: str) -> str:
    """Send a synthetic tool request through the real native tool dispatcher."""
    @tool
    def lookup(exhibit: str) -> str:
        """Find opening information for one museum exhibit."""
        with lesson.observer.observed("langgraph", "tool", "lookup"):
            return lesson.lookup(exhibit)

    request = AIMessage(content="", tool_calls=[
        {"name": "lookup", "args": {"exhibit": exhibit}, "id": "catalog-read"}
    ])
    reply = await ToolNode([lookup], handle_tool_errors=False).ainvoke({"messages": [request]})
    message = reply["messages"][-1]
    if not isinstance(message, ToolMessage) or message.tool_call_id != "catalog-read":
        raise ValueError("Mismatched tool result")
    return message.text


def run(lesson: Inputs) -> str:
    """Route the tool's actual return value into the edited prompt."""
    async def read(state: State) -> State:
        return {"text": await lookup_node(lesson, state["text"])}

    async def answer(state: State) -> State:
        return {"text": lesson.invoke("answer", state["text"])}

    graph = StateGraph(State)
    graph.add_node("read", capture_node(lesson.observer, "read", read))
    graph.add_node("writer", capture_node(lesson.observer, "writer", answer))
    graph.add_edge(START, "read")
    graph.add_edge("read", "writer")
    graph.add_edge("writer", END)
    return asyncio.run(graph.compile().ainvoke({"text": lesson.exhibit}))["text"]


def main() -> None:
    """Run the native workflow and report locally observed event kinds."""
    events: list[dict[str, object]] = []

    def offer(event: dict[str, object]) -> bool:
        events.append(event)
        return True

    observer = Observer(SimpleNamespace(offer=offer))
    exhibit = "Orbit"
    fact = "Orbit opens at 10:30 in Hall B."

    def lookup(name: str) -> str:
        if name != exhibit:
            raise ValueError("Unknown exhibit")
        return fact

    def invoke(step: str, text: str) -> str:
        return "Visitor information: " + text if step == "answer" else text

    with observer.run():
        result = run(SimpleNamespace(
            observer=observer,
            invoke=invoke,
            exhibit=exhibit,
            lookup=lookup,
        ))
    logging.info("%s", result)
    logging.info("ContextPlay events: %s", ", ".join(str(event["kind"]) for event in events))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

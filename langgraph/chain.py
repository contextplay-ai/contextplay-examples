"""Verify topology without running a node, then execute both bindings."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable
from types import SimpleNamespace
from typing import Protocol

if __name__ == "__main__":
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from contextplay.integrations import Observer
from contextplay.integrations.langgraph import capture_node, discover


class Inputs(Protocol):
    """Values and callbacks supplied for one run."""

    observer: Observer
    invoke: Callable[[str, str], str]
    fact: str


class State(TypedDict):
    """The plain-text handoff shared by the graph nodes."""

    text: str


def run(lesson: Inputs) -> str:
    """Discover the research-to-writer edge on a compiled native graph."""
    async def research(state: State) -> State:
        return {"text": lesson.invoke("research", state["text"])}

    async def answer(state: State) -> State:
        return {"text": lesson.invoke("answer", state["text"])}

    graph = StateGraph(State)
    graph.add_node("researcher", capture_node(lesson.observer, "researcher", research))
    graph.add_node("writer", capture_node(lesson.observer, "writer", answer))
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", END)
    port = graph.compile()
    if discover(port, "museum")["edges"] != [{"from": "researcher", "to": "writer", "conditional": False}]:
        raise ValueError("Unexpected handoff")
    return asyncio.run(port.ainvoke({"text": lesson.fact}))["text"]


def main() -> None:
    """Run the native workflow and report locally observed event kinds."""
    events: list[dict[str, object]] = []

    def offer(event: dict[str, object]) -> bool:
        events.append(event)
        return True

    observer = Observer(SimpleNamespace(offer=offer))
    fact = "Orbit opens at 10:30 in Hall B."

    def invoke(step: str, text: str) -> str:
        return "Visitor information: " + text if step == "answer" else text

    with observer.run():
        result = run(SimpleNamespace(
            observer=observer,
            invoke=invoke,
            fact=fact,
        ))
    logging.info("%s", result)
    logging.info("ContextPlay events: %s", ", ".join(str(event["kind"]) for event in events))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

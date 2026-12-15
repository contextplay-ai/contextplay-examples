"""Delegate to a research subgraph and write from its result in a separate node."""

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
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from contextplay.integrations import Observer
from contextplay.integrations.langgraph import capture_node, fork_checkpoint


class Inputs(Protocol):
    """Values and callbacks supplied for one run."""

    observer: Observer
    invoke: Callable[[str, str], str]
    exhibit: str
    run_id: str
    lookup: Callable[[str], str]
    stage: Callable[[str], str]


class State(TypedDict):
    """The plain-text handoff shared by the graph nodes."""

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
    """Execute on a fresh thread. Fork completed state for a preview without rerunning tools."""
    async def read(state: State) -> State:
        return {"text": await lookup_node(lesson, state["text"])}

    async def verify(state: State) -> State:
        return {"text": lesson.invoke("research", state["text"])}

    async def write(state: State) -> State:
        return {"text": lesson.invoke("answer", state["text"])}

    child = StateGraph(State)
    child.add_node("catalog", capture_node(lesson.observer, "catalog", read))
    child.add_node("verify", capture_node(lesson.observer, "verify", verify))
    child.add_edge(START, "catalog")
    child.add_edge("catalog", "verify")
    child.add_edge("verify", END)

    parent = StateGraph(State)
    parent.add_node("researcher", child.compile())
    parent.add_node("writer", capture_node(lesson.observer, "writer", write))
    parent.add_edge(START, "researcher")
    parent.add_edge("researcher", "writer")
    parent.add_edge("writer", END)
    port = parent.compile(checkpointer=InMemorySaver())

    async def preview() -> str:
        thread = {"configurable": {"thread_id": lesson.run_id}}
        await port.ainvoke({"text": lesson.exhibit}, thread)
        _, copy = await fork_checkpoint(port, thread)
        return lesson.stage(copy.values["text"])

    return asyncio.run(preview())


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

    staged: list[str] = []

    def stage(answer: str) -> str:
        staged.append(answer)
        return answer

    def invoke(step: str, text: str) -> str:
        return "Visitor information: " + text if step == "answer" else text

    with observer.run() as run_id:
        result = run(SimpleNamespace(
            observer=observer,
            invoke=invoke,
            exhibit=exhibit,
            run_id=run_id,
            lookup=lookup,
            stage=stage,
        ))
    logging.info("%s", result)
    logging.info("ContextPlay events: %s", ", ".join(str(event["kind"]) for event in events))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

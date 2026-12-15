"""Observe a lookup and identify the approved, synthetic source revision."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, Protocol
from uuid import uuid4

if __name__ == "__main__":
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import Field

from contextplay import digest

from contextplay.integrations import Observer
from contextplay.integrations.deepagents import approved_read
from contextplay.integrations.langchain import CaptureMiddleware


class Inputs(Protocol):
    """Values and callbacks supplied for one run."""

    observer: Observer
    invoke: Callable[[str, str], str]
    exhibit: str
    lookup: Callable[[str], str]


class LocalChat(BaseChatModel):
    """Model port that makes explicit tool requests and consumes their actual results."""

    reply: Callable[[BaseMessage], AIMessage] = Field(exclude=True)

    @property
    def _llm_type(self) -> str:
        return "museum-offline"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "LocalChat":
        """Keep the fixed offline policy while the framework dispatches the registered tools."""
        return self

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        message = self.reply(messages[-1])
        return ChatResult(generations=[ChatGeneration(message=message)])


def use_tool(lesson: Inputs, name: str, arguments: dict[str, str], step: str = "answer") -> LocalChat:
    """Request one native tool on the first turn. Require its result on the second."""
    def reply(last: BaseMessage) -> AIMessage:
        if isinstance(last, ToolMessage):
            if last.name != name or last.status != "success":
                raise ValueError("Expected a successful reply from the selected tool")
            return AIMessage(content=lesson.invoke(step, last.text))
        return AIMessage(content="", tool_calls=[{"name": name, "args": arguments, "id": str(uuid4())}])

    return LocalChat(reply=reply)


def run(lesson: Inputs) -> str:
    """Emit source metadata only when the tool successfully reads the exhibit."""
    @tool
    def lookup(exhibit: str) -> str:
        """Look up a public exhibit from this demonstration's local fixture."""
        fact = lesson.lookup(exhibit)
        approved_read(lesson.observer, "museum", digest(fact), "memory")
        return fact

    agent = create_deep_agent(
        model=use_tool(lesson, "lookup", {"exhibit": lesson.exhibit}),
        tools=[lookup],
        middleware=[CaptureMiddleware(lesson.observer, name="guide", framework="deepagents")],
    )
    result = agent.invoke({"messages": [{"role": "user", "content": lesson.exhibit}]})
    return result["messages"][-1].text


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

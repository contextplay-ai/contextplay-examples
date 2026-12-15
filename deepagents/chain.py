"""Build independent Deep Agents and explicitly pass only verified evidence."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, Protocol

if __name__ == "__main__":
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from contextplay.integrations import Observer
from contextplay.integrations.langchain import CaptureMiddleware


class Inputs(Protocol):
    """Values and callbacks supplied for one run."""

    observer: Observer
    invoke: Callable[[str, str], str]
    fact: str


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


def writer(lesson: Inputs, step: str = "answer") -> LocalChat:
    """Send the final input to the Experiment binding selected by the application."""
    return LocalChat(reply=lambda msg: AIMessage(content=lesson.invoke(step, msg.text)))


def run(lesson: Inputs) -> str:
    """Run two fresh harnesses without sharing their message histories."""
    evidence = lesson.fact
    for step in ("research", "answer"):
        agent = create_deep_agent(
            model=writer(lesson, step),
            middleware=[CaptureMiddleware(lesson.observer, name=step, framework="deepagents")],
        )
        result = agent.invoke({"messages": [{"role": "user", "content": evidence}]})
        evidence = result["messages"][-1].text
    return evidence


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

"""Explicit local orchestration, with an in-memory outbox as the final consumer."""

from __future__ import annotations

import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Protocol

from contextplay.integrations import Observer


class Inputs(Protocol):
    """Values and callbacks supplied for one run."""

    observer: Observer
    invoke: Callable[[str, str], str]
    exhibit: str
    lookup: Callable[[str], str]
    stage: Callable[[str], str]


def research(lesson: Inputs, exhibit: str) -> str:
    """Restrict catalog access to the research role."""
    with lesson.observer.observed("python", "agent", "researcher"):
        with lesson.observer.observed("python", "tool", "lookup"):
            found = lesson.lookup(exhibit)
        return lesson.invoke("research", found)


def run(lesson: Inputs) -> str:
    """Give the writer only the returned evidence and preview its message."""
    evidence = research(lesson, lesson.exhibit)
    with lesson.observer.observed("python", "agent", "writer"):
        answer = lesson.invoke("answer", evidence)
    return lesson.stage(answer)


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

    with observer.run():
        result = run(SimpleNamespace(
            observer=observer,
            invoke=invoke,
            exhibit=exhibit,
            lookup=lookup,
            stage=stage,
        ))
    logging.info("%s", result)
    logging.info("ContextPlay events: %s", ", ".join(str(event["kind"]) for event in events))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()

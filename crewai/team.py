"""CrewAI museum guide · team."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator, Literal, Protocol

if __name__ == "__main__":
    os.environ.update(
        CREWAI_DISABLE_TELEMETRY="true",
        CREWAI_TRACING_ENABLED="false",
        OTEL_SDK_DISABLED="true",
    )

import httpx
from crewai import Agent, Crew, Task
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.tools import tool
from openai import OpenAI

from contextplay.integrations import Observer
from contextplay.integrations.crewai import Listener, listen


class Inputs(Protocol):
    """Values and callbacks supplied for one run."""

    observer: Observer
    invoke: Callable[[str, str], str]
    fact: str
    exhibit: str
    run_id: str
    lookup: Callable[[str], str]
    stage: Callable[[str], str]


Step = Literal["research", "answer"]


def _line(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.MULTILINE)
    if not match or not match.group(1).strip():
        raise ValueError("CrewAI did not supply the expected lesson input")
    return match.group(1).strip()


def _message(lesson: Inputs, request: dict[str, Any]) -> dict[str, Any]:
    """Respond to the exact task, context or tool result in the native request."""
    messages = request["messages"]
    text = "\n".join(message["content"] for message in messages if isinstance(message.get("content"), str))
    step = _line(r"\[lesson-step:(research|answer)\]", text)
    if "[lesson-lookup]" in text:
        results = [
            message["content"] for message in messages
            if message["role"] == "tool" and isinstance(message.get("content"), str)
        ]
        if not results:
            exhibit = _line(r"^Fixture exhibit: ([^\n]+)$", text)
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "lesson-lookup-1", "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"exhibit": exhibit})},
            }]}
        inputs = results[-1]
    elif "[lesson-context]" in text:
        inputs = _line(r"^This is the context you're working with:\n([^\n]+)$", text)
    else:
        inputs = _line(r"^Fixture fact: ([^\n]+)$", text)
    return {"role": "assistant", "content": lesson.invoke(step, inputs)}


@contextmanager
def offline_model(lesson: Inputs) -> Iterator[OpenAICompletion]:
    """Keep the in-process transport open for exactly one crew."""
    def respond(raw: httpx.Request) -> httpx.Response:
        if raw.url.host != "fixture.invalid" or raw.url.path != "/v1/chat/completions":
            raise ValueError("Unexpected lesson provider destination")
        request = json.loads(raw.content)
        message = _message(lesson, request)
        return httpx.Response(200, json={
            "id": "lesson-completion", "object": "chat.completion", "created": 0,
            "model": request["model"],
            "choices": [{
                "index": 0, "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                "message": message,
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        })

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as session:
        class FixtureCompletion(OpenAICompletion):
            """Use CrewAI's native tool-capable model adapter over a local transport."""

            def _build_sync_client(self) -> OpenAI:
                return OpenAI(**self._get_client_params(), http_client=session)

        model = FixtureCompletion(
            model="gpt-4o-mini", base_url="https://fixture.invalid/v1", api_key="synthetic",
            temperature=0, max_retries=0,
        )

        yield model


def guide(model: OpenAICompletion, role: str) -> Agent:
    """Give a single role a bounded number of tool turns."""
    return Agent(
        role=role, goal="Use only approved museum information",
        backstory="You help visitors find the right exhibit.", llm=model,
        allow_delegation=False, max_iter=4, max_retry_limit=0,
    )


def task(lesson: Inputs, step: Step, agent: Agent, predecessor: Task | None = None,
         *, use_lookup: bool = False) -> Task:
    """Teach three input sources, namely a fact, prior task context or a tool result."""
    @tool("lookup")
    def lookup(exhibit: str) -> str:
        """Read the opening hours and hall for one configured museum exhibit."""
        return lesson.lookup(exhibit)

    if use_lookup:
        source = "[lesson-lookup]\nFixture exhibit: {exhibit}"
    elif predecessor is not None:
        source = "[lesson-context]"
    else:
        source = "Fixture fact: {fact}"
    return Task(
        name=step, description=f"[lesson-step:{step}]\n{source}",
        expected_output="One line using the approved exhibit fact.",
        agent=agent, context=[predecessor] if predecessor else None,
        tools=[lookup] if use_lookup else [],
    )


def kickoff(lesson: Inputs, model: OpenAICompletion, agents: list[Agent], tasks: list[Task]) -> str:
    """Register this crew with ContextPlay for the duration of its native run."""
    crew = Crew(
        agents=agents, tasks=tasks, memory=False, cache=False, tracing=False,
        planning=False, stream=False, share_crew=False, verbose=False,
    )
    listener = Listener(lesson.observer, lesson.run_id, [crew, *tasks, *agents, model])
    with listen(listener):
        answer_text = crew.kickoff(inputs={"exhibit": lesson.exhibit, "fact": lesson.fact}).raw
    return answer_text



def run(lesson: Inputs) -> str:
    """Limit catalog access to the researcher and preview the writer’s answer."""
    with offline_model(lesson) as model:
        writer = guide(model, "Museum writer")
        researcher = guide(model, "Museum researcher")
        research = task(lesson, "research", researcher, use_lookup=True)
        answer = task(lesson, "answer", writer, predecessor=research)
        result = kickoff(lesson, model, [researcher, writer], [research, answer])
        return lesson.stage(result)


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
            fact=fact,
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

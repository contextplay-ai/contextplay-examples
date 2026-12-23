"""Guide: record which calls ran, without their text."""

import json
import os

import anthropic

from contextplay import Delivery
from contextplay.integrations import Observer

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")
INSTRUCTION = "You run a museum help desk. Answer from the fact. Reply in one sentence."
TIMES = {"orbit": "Orbit opens at 10:30 in Hall B."}


def get_opening_time(exhibit):
    return TIMES[exhibit]


def write_answer(question, fact):
    reply = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=INSTRUCTION,
        messages=[{"role": "user", "content": f"Question: {question}\nFact: {fact}"}],
    )
    return "".join(block.text for block in reply.content if block.type == "text")


events = []
delivery = Delivery(events.extend)
observer = Observer(delivery)

with observer.run():
    with observer.observed("python", "tool", "get_opening_time"):
        fact = get_opening_time("orbit")
    with observer.observed("python", "model", "write_answer"):
        answer = write_answer("When does Orbit open?", fact)

delivery.close()
print(answer)
for event in events:
    print(f"{event['kind']:6}{event['path'][-1]:18}{event['status']}")
with open("events.json", "w") as file:
    json.dump(events, file, indent=2)

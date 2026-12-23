"""Follow a streamed Claude answer: read one to its end, then leave another one early."""

import os
import secrets

import anthropic

from contextplay import Delivery
from contextplay.streams import StreamIdentity, StreamObserver, StreamPolicy

events = []
delivery = Delivery(events.extend)
policy = StreamPolicy(sample_per_million=1_000_000, chunks_per_part=1)
observer = StreamObserver(delivery, policy, secrets.token_bytes(32))

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")
INSTRUCTION = "You run a museum help desk. Orbit opens at 10:30 in Hall B. Reply in one sentence."


def answer(visitor, question, leaves_early=False):
    call = StreamIdentity(run=visitor, invocation="answer")
    with client.messages.stream(
        model=MODEL,
        max_tokens=16000,
        system=INSTRUCTION,
        messages=[{"role": "user", "content": question}],
    ) as stream:
        for text in observer.stream(call, stream.text_stream):
            print(text, end="", flush=True)
            if leaves_early:
                break
    print()


answer("first-visitor", "When does Orbit open?")
answer("second-visitor", "When does Orbit open?", leaves_early=True)

delivery.close()
for visitor in ("first-visitor", "second-visitor"):
    kinds = [event["kind"] for event in events if event["run"] == visitor]
    print(f"{visitor:15} {' '.join(kinds)}")

"""A scripted stand-in for the Anthropic and OpenAI APIs, used only to check the examples offline.

It answers the museum questions in these examples from the facts it finds in each request, and it
refuses what the real services refuse for current models. It says nothing about how a real model
answers. Run it with: python standin.py PORT LOG_FILE (port 0 picks a free one and prints it).
"""

import json
import re
import sys
from base64 import b64encode
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from threading import Lock

LOCK, IDS = Lock(), count(1)
SIGNED: set[str] = set()  # signatures of the thinking blocks handed out so far
OPENAI_REASONING: dict[str, str] = {}  # function_call item id -> the reasoning item it came with


class Refused(Exception):
    """A request the real service would answer with HTTP 400."""


def require(condition, message):
    if not condition:
        raise Refused(message)


# ---- The scripted model ----------------------------------------------------------------------


QUESTION = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"


def decide(system, tools, context, done):
    """Return the next tool calls, or the final sentence. Facts come only from the request."""
    asked = [name for name, _ in done]
    request = context.strip().split("\n")[0]
    rounds = [
        [("get_opening_time", {"exhibit": "Orbit"})],
        [("get_exhibit", {"name": "Orbit"})],
        [("get_ticket_price", {"visitor": "adult"}), ("get_ticket_price", {"visitor": "child"})],
        [("get_bag_rule", {"bag": "backpack"})] if "bag" in system.lower() else [],
        [("add_up", {"prices": [12, 12, 5]})],
        [(name, {"request": request}) for name in ("ask_scout", "ask_cashier", "scout", "cashier")],
    ]
    if "task" in tools and "scout" in tools["task"]:
        rounds = [[("task", {"description": QUESTION, "subagent_type": name}) for name in ("scout", "cashier")]]
    for calls in rounds:
        ready = [call for call in calls if call[0] in tools and call not in done]
        if ready and not (calls[0][0] == "task" and "task" in asked):
            return ready

    # From here on the model answers. It repeats facts from the request and follows the instruction.
    rules = system.lower()
    opening = re.search(r"Orbit opens at (\d\d:\d\d) in (Hall [A-Z])", context + system)
    bag = re.search(r"[Bb]ackpacks go in ([^.]*)\.", context)
    adds = re.search(r"12 \+ 12 \+ 5 = 29", context)
    total = adds or re.search(r"\b29\b", context)
    adult, child = re.search(r"adult ticket costs 12", context), re.search(r"child ticket costs 5", context)

    if "backpack into orbit" in context.lower():
        require(bag, "stand-in: the bags page never reached the model")
        page = " (guide page: bags)" if "name of the page" in rules else ""
        return f"No. Backpacks go in {bag[1]}{page}."
    today = "Today: " if "'today:'" in rules else ""
    question = context.rpartition("Question: ")[2].split("\n")[0].lower()
    greeting = "Welcome! " if "greet the visitor" in rules else ""
    day = "today " if "say 'today'" in rules else ""
    if "day the visitor asks about" in rules and "tomorrow" in question:
        day = "tomorrow "
    lunch = re.search(r"(The cafe in Hall [A-Z] serves lunch) (from \d\d:\d\d\.)", context)
    if lunch and "lunch" in question:
        return f"{greeting}{lunch[1]} {day}{lunch[2]}"
    if "one word: hours or tickets" in rules:
        return "tickets" if "ticket" in context else "hours"
    if "ticket cost" in context and "ticket costs" in system:
        return today + re.search(r"An adult ticket costs [^.]*\.", system)[0]
    said = []
    if opening:
        time, hall = opening.groups()
        if "hall before the time" in rules:
            said.append(f"Go to {hall}: Orbit opens at {time}.")
        else:
            said.append(f"{greeting}{today}Orbit opens {day}at {time} in {hall}.")
    if total or (adult and child):
        shown = "12 + 12 + 5 = 29" if adds or "show the sum" in rules else "29"
        said.append(f"You pay {shown} euros.")
    if bag:
        said.append("Backpacks go in a locker.")
    require(said, "stand-in: no museum fact reached the model")
    return " ".join(said)


# ---- Anthropic Messages API ------------------------------------------------------------------

ANTHROPIC_FIELDS = {
    "model", "max_tokens", "messages", "system", "tools", "tool_choice", "metadata", "stop_sequences", "stream",
    "thinking", "output_config", "cache_control", "service_tier", "context_management", "fallbacks",
}


def flat(content):
    """Text of a string or of a list of content blocks."""
    if isinstance(content, str):
        return content
    return "\n".join(flat(block.get("text") or block.get("content") or "") for block in content or [])


def bare(value):
    """Drop cache markers. They are not part of what a thinking block is tied to."""
    if isinstance(value, dict):
        return {key: bare(item) for key, item in value.items() if key != "cache_control"}
    return [bare(item) for item in value] if isinstance(value, list) else value


def signature(body, before):
    """What a thinking block is tied to: the system prompt, the tools and every earlier message."""
    tools = sorted(json.dumps(bare(tool), sort_keys=True) for tool in body.get("tools") or [])
    kept = []
    for message in before:
        content = message["content"]
        content = [{"type": "text", "text": content}] if isinstance(content, str) else bare(content)
        kept.append([message["role"], [b for b in content if b["type"] not in ("thinking", "redacted_thinking")]])
    system = flat(body.get("system") or "")
    return b64encode(sha256(json.dumps([system, tools, kept], sort_keys=True).encode()).digest()).decode()


def anthropic(body, headers):
    bearer = headers.get("authorization", "").startswith("Bearer ")  # SDK 2.0 and later; older ones send x-api-key
    require(bearer or headers.get("x-api-key"), "authentication_error: x-api-key header is required")
    extra = set(body) - ANTHROPIC_FIELDS
    for name in ("temperature", "top_p", "top_k"):
        require(name not in body, f"`{name}` is not supported for this model.")
    require(not extra, f"{sorted(extra)}: Extra inputs are not permitted")
    require(0 < body.get("max_tokens", 0) <= 128000, "max_tokens: must be between 1 and 128000")
    thinking = body.get("thinking") or {}
    require(thinking.get("type", "adaptive") == "adaptive", f"thinking.type.{thinking.get('type')}: not supported")
    choice = (body.get("tool_choice") or {}).get("type", "auto")
    require(choice in ("auto", "none"), 'tool_choice: type "tool" and "any" are not supported for this model.')
    messages = body["messages"]
    require(messages and messages[0]["role"] == "user", "messages: first message must use the user role")
    require(messages[-1]["role"] != "assistant", "This model does not support assistant message prefill.")

    context, done, waiting = [], [], {}
    for index, message in enumerate(messages):
        content = message["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        require(blocks, f"messages.{index}: content must be non-empty")
        results = {block["tool_use_id"] for block in blocks if block["type"] == "tool_result"}
        require(results == set(waiting), f"messages.{index}: tool_use ids and tool_result blocks do not match")
        waiting = {}
        for place, block in enumerate(blocks):
            where = f"messages.{index}.content.{place}"
            if block["type"] == "text":
                require(block["text"].strip(), f"{where}: text content blocks must be non-empty")
                if message["role"] == "user":
                    context.append(block["text"])
            elif block["type"] == "tool_result":
                context.append(flat(block.get("content")))
            elif block["type"] == "tool_use":
                waiting[block["id"]] = block
                done.append((block["name"], block["input"]))
            elif block["type"] == "thinking":
                require(block.get("signature") in SIGNED, f"{where}: Invalid `signature` in `thinking` block.")
                require(block["signature"] == signature(body, messages[:index]), f"{where}: Invalid `signature` in "
                        "`thinking` block. The block is bound to a different conversation.")
    require(not waiting, "messages: tool_use without a tool_result")

    tools = {tool["name"]: json.dumps(tool) for tool in body.get("tools") or []}
    system = flat(body.get("system") or "")
    answer = decide(system, tools if choice == "auto" else {}, "\n".join(context), done)
    signed = signature(body, messages)
    SIGNED.add(signed)
    content = [{"type": "thinking", "thinking": "", "signature": signed}]
    if isinstance(answer, str):
        content.append({"type": "text", "text": answer})
    else:
        content += [{"type": "tool_use", "id": f"toolu_{next(IDS):04}", "name": name, "input": args}
                    for name, args in answer]
    return {
        "id": f"msg_{next(IDS):04}", "type": "message", "role": "assistant", "model": body["model"],
        "content": content, "stop_reason": "end_turn" if isinstance(answer, str) else "tool_use",
        "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def anthropic_events(message):
    """The same message as server-sent events, for clients that stream."""
    yield "message_start", {"message": {**message, "content": [], "stop_reason": None}}
    for index, block in enumerate(message["content"]):
        if block["type"] == "tool_use":
            empty, deltas = {**block, "input": {}}, [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        elif block["type"] == "text":
            empty, deltas = {**block, "text": ""}, [{"type": "text_delta", "text": block["text"]}]
        else:
            empty = {**block, "signature": ""}
            deltas = [{"type": "thinking_delta", "thinking": ""}, {"type": "signature_delta", "signature": block["signature"]}]
        yield "content_block_start", {"index": index, "content_block": empty}
        for delta in deltas:
            yield "content_block_delta", {"index": index, "delta": delta}
        yield "content_block_stop", {"index": index}
    yield "message_delta", {"delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                            "usage": {"output_tokens": 10}}
    yield "message_stop", {}


# ---- OpenAI APIs -----------------------------------------------------------------------------


def openai_common(body, headers):
    require(headers.get("authorization", "").startswith("Bearer "), "You didn't provide an API key.")
    for name in ("temperature", "top_p", "stop", "presence_penalty", "frequency_penalty"):
        require(body.get(name) in (None, 1), f"Unsupported parameter: '{name}' is not supported with this model.")


def chat(body, headers):
    openai_common(body, headers)
    require("max_tokens" not in body, "Unsupported parameter: 'max_tokens' is not supported with this model. "
            "Use 'max_completion_tokens' instead.")
    require(not body.get("tools"), "Function tools with reasoning_effort are not supported for this model in "
            "/v1/chat/completions. To use function tools, use /v1/responses.")
    system = "\n".join(flat(m["content"]) for m in body["messages"] if m["role"] in ("system", "developer"))
    context = "\n".join(flat(m["content"]) for m in body["messages"] if m["role"] not in ("system", "developer"))
    message = {"role": "assistant", "content": decide(system, {}, context, []), "refusal": None}
    return {
        "id": f"chatcmpl-{next(IDS)}", "object": "chat.completion", "created": 0, "model": body["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": "stop", "logprobs": None}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


def responses(body, headers):
    openai_common(body, headers)
    require("max_tokens" not in body, "Unknown parameter: 'max_tokens'.")
    items = body["input"] if isinstance(body["input"], list) else [{"role": "user", "content": body["input"]}]
    system, context, done, waiting = [body.get("instructions") or ""], [], [], set()
    reasoning = {item.get("id") for item in items if item.get("type") == "reasoning"}
    for index, item in enumerate(items):
        kind = item.get("type", "message")
        if kind == "message":
            if item["role"] in ("system", "developer"):
                system.append(flat(item["content"]))
            elif item["role"] == "user":
                context.append(flat(item["content"]))
        elif kind == "function_call":
            needs = OPENAI_REASONING.get(item.get("id") or "")
            require(not needs or needs in reasoning, f"Item '{item.get('id')}' of type 'function_call' was provided "
                    f"without its required 'reasoning' item: '{needs}'.")
            waiting.add(item["call_id"])
            done.append((item["name"], json.loads(item["arguments"])))
        elif kind == "function_call_output":
            require(item["call_id"] in waiting, f"No tool call found for function call output {item['call_id']}.")
            waiting.discard(item["call_id"])
            context.append(flat(item["output"]))
        else:
            require(kind == "reasoning", f"input[{index}]: unknown item type {kind}")
    require(not waiting, f"No tool output found for function call {sorted(waiting)}.")
    tools = {tool["name"]: json.dumps(tool) for tool in body.get("tools") or [] if tool["type"] == "function"}
    answer = decide("\n".join(system), tools, "\n".join(context), done)
    thought = {"type": "reasoning", "id": f"rs_{next(IDS):04}", "summary": [], "encrypted_content": "synthetic"}
    if isinstance(answer, str):
        text = {"type": "output_text", "text": answer, "annotations": [], "logprobs": []}
        output = [thought, {"type": "message", "id": f"msg_{next(IDS):04}", "role": "assistant",
                            "status": "completed", "content": [text]}]
    else:
        output = [thought]
        for name, args in answer:
            item = {"type": "function_call", "id": f"fc_{next(IDS):04}", "call_id": f"call_{next(IDS):04}",
                    "name": name, "arguments": json.dumps(args), "status": "completed"}
            OPENAI_REASONING[item["id"]] = thought["id"]
            output.append(item)
    return {
        "id": f"resp_{next(IDS):04}", "object": "response", "created_at": 0, "status": "completed", "error": None,
        "incomplete_details": None, "instructions": None, "metadata": {}, "model": body["model"], "output": output,
        "parallel_tool_calls": True, "temperature": 1.0, "top_p": 1.0, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 5}},
    }


# ---- The server ------------------------------------------------------------------------------

ROUTES = {"/v1/messages": anthropic, "/v1/chat/completions": chat, "/v1/responses": responses}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        """Stay quiet. Every request goes to the log file instead."""

    def reply(self, status, data, kind="application/json"):
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        path = self.path.split("?")[0]
        error = None
        with LOCK:
            try:
                require(path in ROUTES, f"stand-in: no route {path}")
                answer = ROUTES[path](body, {key.lower(): value for key, value in self.headers.items()})
                require(not body.get("stream") or path == "/v1/messages", "stand-in: only Messages can stream")
            except Refused as refusal:
                error = str(refusal)
            with open(sys.argv[2], "a") as log:
                log.write(json.dumps({"path": path, "error": error, "body": body}) + "\n")
        if error:
            self.reply(400, json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": error}}).encode())
        elif body.get("stream"):
            events = "".join(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"
                             for name, data in anthropic_events(answer))
            self.reply(200, events.encode(), "text/event-stream")
        else:
            self.reply(200, json.dumps(answer).encode())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler)
    print(f"http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()

# ContextPlay Examples

Run a synthetic workflow unchanged, observe its framework entries, or test an
edit to a registered two-call chain. Each application file contains all of
its data, tools and deterministic model behavior.

| Track | Example |
| --- | --- |
| [Python](python/standalone/README.md) | Label a parcel using functions from the standard library. |
| [LangGraph](langgraph/standalone/README.md) | Pass a tide reading through graph state to a gate dispatcher. |
| [LangChain](langchain/standalone/README.md) | Compose the tide reader and writer in a runnable sequence. |
| [Deep Agents](deepagents/standalone/README.md) | Hand off the reading between two offline agents. |
| [Google ADK](adk/standalone/README.md) | Carry a reservation between agents through session state. |
| [CrewAI](crewai/standalone/README.md) | Pass an inventory reservation through sequential task context. |

Each track includes a prompt, chain, tool and team application. Start with the
plain Python chain from the repository root.

```sh
python3 python/standalone/chain.py
```

For a native framework, use CPython 3.13 and uv. Install the track's pinned
direct dependencies in a separate environment.

```sh
uv venv --python 3.13 .venv-demo
uv pip install --python .venv-demo/bin/python -r langgraph/standalone/requirements.txt
.venv-demo/bin/python langgraph/standalone/chain.py
```

Follow [Observe a workflow](standalone-checkout.md) to install the ContextPlay
SDK from the pinned core revision. Follow [Replay a registered edit](replay-checkout.md)
to build the planner and run the two scopes. Running these examples requires
no credentials or deployed service. Initial dependency and core installation
requires network access.

## Verify locally

Run `python3 tests/catalog.py` to check application syntax and the replay
registrations without installing any framework. After the SDK and LangGraph
are installed and the planner is built, run `.venv-demo/bin/python tests/replay.py`
with `CONTEXTPLAY_PLANNER_EXECUTABLE` set as shown in the replay guide. It checks
both scope orders, saved handoffs and malformed registrations.

For all tracks, install the SDK and LangChain, LangGraph, Deep Agents and ADK
in one environment. Install the SDK and CrewAI in a separate environment.
Pass the CrewAI interpreter to `tests/standalone.py --crew-python PATH` and pass
both interpreters to `tests/replay.py --python PATH --crew-python PATH`. The
observer suite checks that each file emits the same result by itself and when
run through the observation launcher.

## Source and updates

This checkout contains the standalone apps and the core lesson tree. For the [shared lab and SDK lessons](README.md), use a recursive ContextPlay core checkout.
The observer and replay launchers mirror the
[pinned core revision](https://github.com/contextplay-ai/contextplay/tree/6a8aa809229f64531c3f832197d6ed4e62192f41).
Keep `CORE_REVISION`, the launchers and profile version pins aligned when
syncing a new core version. Review changes to a chain before updating its
adjacent SHA-256 pin. See the
[documentation repository](https://github.com/contextplay-ai/contextplay-docs)
for the complete handbook and walkthrough.

## License

[Apache License 2.0](LICENSE) · [Notices](NOTICE)

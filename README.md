<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/lockup-reverse.svg">
    <img src="brand/lockup.svg" width="248" alt="ContextPlay">
  </picture>
</p>

# ContextPlay examples

**Change the context. Keep the code.** Build a small app on a real model, change one instruction, and compare the old answer with the new one.

[Core](https://github.com/contextplay-ai/contextplay) · [Documentation](https://contextplay-ai.github.io/contextplay/docs/) · [Examples](https://github.com/contextplay-ai/contextplay-examples)

## Start with your framework

Pick your framework and the kind of app you are building. Each page builds one file step by step, runs it on a real model, and shows where ContextPlay fits. You need your own Anthropic API key, or an OpenAI key for the five frameworks.

| Framework | 1. One prompt | 2. Your documents | 3. One tool | 4. Several tools | 5. A team |
| --- | --- | --- | --- | --- | --- |
| [LangGraph](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langgraph.html) | [Level 1](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langgraph-simple-prompt.html) | [Level 2](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langgraph-rag.html) | [Level 3](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langgraph-one-tool.html) | [Level 4](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langgraph-many-tools.html) | [Level 5](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langgraph-multi-agent.html) |
| [LangChain](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langchain.html) | [Level 1](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langchain-simple-prompt.html) | [Level 2](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langchain-rag.html) | [Level 3](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langchain-one-tool.html) | [Level 4](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langchain-many-tools.html) | [Level 5](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langchain-multi-agent.html) |
| [Deep Agents](https://contextplay-ai.github.io/contextplay/docs/handbook/example-deepagents.html) | [Level 1](https://contextplay-ai.github.io/contextplay/docs/handbook/example-deepagents-simple-prompt.html) | [Level 2](https://contextplay-ai.github.io/contextplay/docs/handbook/example-deepagents-rag.html) | [Level 3](https://contextplay-ai.github.io/contextplay/docs/handbook/example-deepagents-one-tool.html) | [Level 4](https://contextplay-ai.github.io/contextplay/docs/handbook/example-deepagents-many-tools.html) | [Level 5](https://contextplay-ai.github.io/contextplay/docs/handbook/example-deepagents-multi-agent.html) |
| [Google ADK](https://contextplay-ai.github.io/contextplay/docs/handbook/example-adk.html) | [Level 1](https://contextplay-ai.github.io/contextplay/docs/handbook/example-adk-simple-prompt.html) | [Level 2](https://contextplay-ai.github.io/contextplay/docs/handbook/example-adk-rag.html) | [Level 3](https://contextplay-ai.github.io/contextplay/docs/handbook/example-adk-one-tool.html) | [Level 4](https://contextplay-ai.github.io/contextplay/docs/handbook/example-adk-many-tools.html) | [Level 5](https://contextplay-ai.github.io/contextplay/docs/handbook/example-adk-multi-agent.html) |
| [CrewAI](https://contextplay-ai.github.io/contextplay/docs/handbook/example-crewai.html) | [Level 1](https://contextplay-ai.github.io/contextplay/docs/handbook/example-crewai-simple-prompt.html) | [Level 2](https://contextplay-ai.github.io/contextplay/docs/handbook/example-crewai-rag.html) | [Level 3](https://contextplay-ai.github.io/contextplay/docs/handbook/example-crewai-one-tool.html) | [Level 4](https://contextplay-ai.github.io/contextplay/docs/handbook/example-crewai-many-tools.html) | [Level 5](https://contextplay-ai.github.io/contextplay/docs/handbook/example-crewai-multi-agent.html) |
| [Plain Python](https://contextplay-ai.github.io/contextplay/docs/handbook/example-python.html) | [Level 1](https://contextplay-ai.github.io/contextplay/docs/handbook/example-python-simple-prompt.html) | [Level 2](https://contextplay-ai.github.io/contextplay/docs/handbook/example-python-rag.html) | [Level 3](https://contextplay-ai.github.io/contextplay/docs/handbook/example-python-one-tool.html) | [Level 4](https://contextplay-ai.github.io/contextplay/docs/handbook/example-python-many-tools.html) | [Level 5](https://contextplay-ai.github.io/contextplay/docs/handbook/example-python-multi-agent.html) |
| [Node.js](https://contextplay-ai.github.io/contextplay/docs/handbook/example-node.html) | [Level 1](https://contextplay-ai.github.io/contextplay/docs/handbook/example-node-simple-prompt.html) | [Level 2](https://contextplay-ai.github.io/contextplay/docs/handbook/example-node-rag.html) | [Level 3](https://contextplay-ai.github.io/contextplay/docs/handbook/example-node-one-tool.html) | [Level 4](https://contextplay-ai.github.io/contextplay/docs/handbook/example-node-many-tools.html) | [Level 5](https://contextplay-ai.github.io/contextplay/docs/handbook/example-node-multi-agent.html) |

The finished files are in [step-by-step/](step-by-step/README.md).

## Run an example without a key

The other examples in this repository use scripted models, so every run gives the same answer and nothing leaves your machine. [Run a plain Python example](QUICKSTART.md) or [try a two-call replay](replay.md) with a registered chain. The lab and integration commands below run from the ContextPlay core checkout with this repository mounted at `examples/`.

**[Start with an unchanged workflow](standalone.md)**. Copy a single script, run it normally, then use the external observer. Each of the 24 files includes its own inputs, model and tool logic. No shared lesson code or ContextPlay imports are required.

| Framework | First prompt | Multi-agent workflow with a tool |
| --- | --- | --- |
| [LangGraph](langgraph/standalone/README.md) | [prompt.py](langgraph/standalone/prompt.py) | [team.py](langgraph/standalone/team.py) |
| [LangChain](langchain/standalone/README.md) | [prompt.py](langchain/standalone/prompt.py) | [team.py](langchain/standalone/team.py) |
| [Deep Agents](deepagents/standalone/README.md) | [prompt.py](deepagents/standalone/prompt.py) | [team.py](deepagents/standalone/team.py) |
| [Google ADK](adk/standalone/README.md) | [prompt.py](adk/standalone/prompt.py) | [team.py](adk/standalone/team.py) |
| [CrewAI](crewai/standalone/README.md) | [prompt.py](crewai/standalone/prompt.py) | [team.py](crewai/standalone/team.py) |
| [Plain Python](python/standalone/README.md) | [prompt.py](python/standalone/prompt.py) | [team.py](python/standalone/team.py) |

See the [full index](standalone.md#pick-one-independent-file) for chains, function calling, installation and how to observe your own script. The [parity checks](https://github.com/contextplay-ai/contextplay-docs/blob/main/standalone-tests.md) run each file separately with and without observation.

## Add ContextPlay to an existing app

Run the unchanged version first. Then open the file for your framework below. Look for `with observer.run()` and the framework hook. The deterministic model and sample tools keep the tutorial offline. Keep your existing model and tools in your own app.

| Framework | Where to add observation | Copyable example |
| --- | --- | --- |
| LangGraph | Wrap the function passed to `add_node` with `capture_node`. | [Writer node](langgraph/prompt.py) |
| LangChain | Add `CaptureMiddleware` to the agent's middleware list. | [Writer agent](langchain/prompt.py) |
| Deep Agents | Add the same middleware with `framework="deepagents"`. | [Deep agent](deepagents/prompt.py) |
| Google ADK | Pass `Callbacks` to the agent and observe the runner's event stream. | [ADK callback](adk/prompt.py) |
| CrewAI | Register a scoped `Listener` around kickoff. | [Crew listener](crewai/prompt.py) |
| Python | Wrap the model call with `observer.observed`. | [Plain function](python/prompt.py) |

Each file logs the answer and observed event kinds locally. Observation alone does not retain the inputs needed for replay. The [two-call quickstart](python/quickstart.py) shows how to supply an approved input and compare an edit.

## Optional lab for prompt editing and replay

Each instrumented museum lesson is a single runnable file. Copy one of the
four files in a track to another directory, then run it with the installed
ContextPlay SDK and the track's framework. The lesson contains its synthetic
input and model and emits metadata through the SDK. The optional comparison
runner lets you configure the fixture and try a draft in both scopes.

A visitor asks when **Orbit** opens. The research step finds the answer. You want to change how the writer introduces it. Can you try the new wording without running the researcher, calling a tool or sending a message?

Use the same small problem in six tracks. Each starts with a single prompt and ends with a researcher, a writer, a catalog tool and an in-memory message preview. The five framework tracks use their native runtimes with deterministic model responses. The Python track shows the same responsibilities as ordinary functions. No service, model key or provider account is needed.

## 1. Try your first edit

From the repository root, use Python 3.11 or later and uv. Installation may download packages. The lessons run offline.

```sh
uv sync --locked
.venv/bin/python -m examples.python.quickstart
```

Open [quickstart.py](python/quickstart.py) beside the results.

```text
Released answer    Visitor information: Orbit opens at 10:30 in Hall B.
One prompt         Today: Orbit opens at 10:30 in Hall B.
Full workflow      Today: Orbit opens at 10:30 in Hall B.
Saved input        Today: Orbit opens at 10:30 in Hall B.
Changed input      rejected before inference
```

The first prompt runs before a trace exists. The workflow then supplies a real saved call from the baseline. The example verifies that both inputs produce the same edited request. Finally it changes the saved input without updating the recorded request and checks that reconstruction fails.

## 2. Choose a framework

Read across a row in order. Follow the framework name for installation, diagrams, HTTP examples and troubleshooting. Each code link goes directly to a runnable lesson.

| Guide | Beginner · one prompt | Beginner · two steps | Intermediate · tool use | Advanced · orchestration |
| --- | --- | --- | --- | --- |
| [Python SDK](python/README.md) | [Call a binding](python/prompt.py) | [Pass a result](python/chain.py) | [Observe a function](python/tools.py) | [Split roles](python/team.py) |
| [LangGraph](langgraph/README.md) | [Wrap a node](langgraph/prompt.py) | [Discover edges](langgraph/chain.py) | [Dispatch a ToolNode](langgraph/tools.py) | [Fork subgraph output](langgraph/team.py) |
| [LangChain](langchain/README.md) | [Add middleware](langchain/prompt.py) | [Compose runnables](langchain/chain.py) | [Return a tool message](langchain/tools.py) | [Expose an agent as a tool](langchain/team.py) |
| [Deep Agents](deepagents/README.md) | [Observe a writer](deepagents/prompt.py) | [Isolate histories](deepagents/chain.py) | [Record a source](deepagents/tools.py) | [Delegate a task](deepagents/team.py) |
| [Google ADK](adk/README.md) | [Run an agent](adk/prompt.py) | [Pass session state](adk/chain.py) | [Call a function](adk/tools.py) | [Sequence agents](adk/team.py) |
| [CrewAI](crewai/README.md) | [Assign a task](crewai/prompt.py) | [Supply task context](crewai/chain.py) | [Enable a task tool](crewai/tools.py) | [Build a crew](crewai/team.py) |

Python and LangGraph work in the base environment. For the other frameworks use the individual guides or install the full set below. Use the explicit interpreter paths so the project environment stays unchanged.

```sh
uv venv --python 3.13 tmp/museum
uv pip install --python tmp/museum/bin/python -e . \
  -r examples/langgraph/requirements.txt -r examples/langchain/requirements.txt \
  -r examples/deepagents/requirements.txt -r examples/adk/requirements.txt fastapi uvicorn
uv venv --python 3.13 tmp/museum-crew
uv pip install --python tmp/museum-crew/bin/python -e . -r examples/crewai/requirements.txt fastapi uvicorn
```

### Go and Java observation examples

The [Go program](go/README.md) and [Java program](jvm/README.md) each offer four additional offline exercises. Choose `prompt`, `chain`, `tools` or `team` and inspect the metadata emitted by real application callbacks. Find the model invocation and its provider attempt by their shared ID. In the team lesson, confirm that the tool belongs to the researcher.

Use the six Python tracks for the two-scope editing exercises below. The Go and Java recorders demonstrate observation. Their [remote clients](https://github.com/contextplay-ai/contextplay-docs/blob/main/remote-clients.md) can separately request a registered experiment from the service.

### Advanced streaming exercises

Follow [Python and Node callback delivery](streaming/README.md) to see native tool fragments, compare early stop with task cancellation, and inspect what an explicit retry records. Run `.venv/bin/python -m examples.streaming.push gap` or, after building the SDK, `node examples/streaming/push.mjs gap`.

Try the [Go](go/stream/README.md) and [Java](jvm/stream/README.md) pull streams. Compare a normal response with a sequence gap, a missing final marker, an early stop, cancellation, a failed pull and an explicit retry. The [walkthrough](https://github.com/contextplay-ai/contextplay-docs/blob/main/provider-streams.md) shows how to read each result and how to connect a provider.

## 3. Compare two ways to run the same draft

```sh
.venv/bin/python -m examples.runner langgraph team --scope prompt --compare
.venv/bin/python -m examples.runner langgraph team --scope workflow --compare
```

The arguments select the **framework** and **lesson**. The **scope** controls which parts run. For example, `prompt --scope workflow` runs a native one-step application. In contrast, `team --scope prompt` calls only the answer binding with an explicit fact from YAML. Either command can come first. Omit `--compare` for the candidate alone.

| Lesson in workflow scope | Steps in each arm | Catalog reads | Messages staged |
| --- | --- | ---: | ---: |
| prompt | answer | 0 | 0 |
| chain | research → answer | 0 | 0 |
| tools | answer | 1 | 0 |
| team | research → answer | 1 | 1 |
| **Any lesson in prompt scope** | **answer** | **0** | **0** |

Read `arms.candidate.answer` and compare its `answer_request` digest across scopes. The same fact and edit should produce identical requests. Compare the digest with `arms.baseline.answer_request` to see the effect of the edit. The `release` digest stays fixed. Counts inside each arm describe that arm alone. The `observations` and `paths` fields summarize the entire run. A framework can emit several lifecycle events or a tool-selection turn for a single experiment step.

## 4. Make it yours

Use a single line of printable text for each exhibit and room, with no spaces at either end. The marker `[lesson-` is reserved for the CrewAI fixture. Every track validates these fields before a run so the same input works across frameworks.

1. Change only `draft` in the selected track's `config.yaml` to `"Doors open soon! "`. Repeat the comparison. Which answer changed?
2. Set `opening` to `"09:15"`. Compare the tool result with isolated input. Both paths should use the new time.
3. Run `tools` and `team` back to back. Find where the researcher hands off to the writer and where the message is staged.
4. In [comparison harness](lab/experiment.py) follow `Experiment(release, render, infer, workflow)`. A recipe renders a request, the provider receives it, and only the workflow calls the native lesson. In your own application, keep those boundaries and make each model call through `invoke(step, inputs)`. Keep delivery outside the experiment.

The examples use synthetic data, a local provider and temporary state. They neither publish releases nor populate the studio database. Native integrations observe framework behavior. The isolated request targets the example's model interface and does not reconstruct a provider's full native wire payload. The CLI strips inherited credentials and uses a Python audit hook against socket access. This guard is for trusted example code, not an operating system sandbox.

## 5. Check your setup

Start with `.venv/bin/python -m examples.matrix langgraph` to inspect your installed version and hooks before running a lesson. Add `--exercise` to test both scopes. Follow the [compatibility table](STARTUP.md) for the other tracks and examples of an incompatible environment.

Check `observations` inside each arm to see what the framework reported for that run. The top-level `provider_evidence` field checks the terminal records against the actual ordered requests. A missing record leaves this field `incomplete` even if the model returned an answer.

```sh
.venv/bin/python -m examples.check python langgraph
tmp/museum/bin/python -m examples.check --http python langgraph langchain deepagents adk
tmp/museum-crew/bin/python -m examples.check --http crewai
```

[The checker](check.py) verifies both scopes in alternating order, the released recipe, the exact answer request, per-arm effects and native observations. It also verifies candidate-only team execution. The optional HTTP checks use FastAPI's test client and reject unsupported fields and unknown lesson names. For scripts using `python -m examples.<track>.api LESSON`, switch to
`python -m examples.runner TRACK LESSON`. The loopback FastAPI factory is
`examples.runner:create_app` with the track in `CONTEXTPLAY_LESSON_TRACK`.
The `POST /execute` request and response are the same. See [the platform API](https://github.com/contextplay-ai/contextplay-docs/blob/main/platform-api.md) for persistent workflows.

## Replay without a shared harness

Each standalone chain supports [an external replay profile](replay.md). The command can isolate the final writer or exercise the entire chain. Try both before saving any input.

# LangGraph museum guide

**Beginner to advanced** · Single prompt, chain, tool calling and multi-agent orchestration

Wrap a node with `capture_node` before you compile a `StateGraph`. Both actions use the same answer recipe. The workflow passes text between graph nodes and the isolated action takes that text as explicit input.

Inspect the graph topology with `discover`. Then follow a structured tool call through a real `ToolNode`. The last lesson embeds the research graph inside its parent, saves the final state in memory and previews a fork without a second lookup.

## Run one file

With the [installation below](#prerequisites-and-setup) complete, copy `prompt.py`, `chain.py`,
`tools.py` or `team.py` to another directory and run it there with the same
interpreter.

```sh
python -I prompt.py
```

Each file uses an embedded synthetic exhibit and reports the workflow answer
and local ContextPlay event kinds. The comparison runner reads this track's
`config.yaml` when you want to change the fixture or compare prompt and workflow
scopes.

## Architecture

[![LangGraph research subgraph, writer and checkpoint preview](../diagrams/langgraph.svg)](../diagrams/langgraph.svg)

The optional [comparison harness](../lab/experiment.py) connects both paths to the same ContextPlay experiment. Choose workflow scope to run the native team. Prompt scope uses the supplied fact directly.

## Prerequisites and setup

Run from the repository root. Use uv and Python 3.13 for this standalone setup. Installation may need a network connection. The lessons use a synthetic catalog and an offline model. No API keys or running services are required.

```sh
uv venv --python 3.13 tmp/museum-langgraph
. tmp/museum-langgraph/bin/activate
uv pip install -e . -r examples/langgraph/requirements.txt
```

## Project files

| File | What to look for |
| --- | --- |
| [prompt.py](prompt.py) | Observe one async writer node |
| [chain.py](chain.py) | Check the compiled researcher-to-writer edge |
| [tools.py](tools.py) | Match the ToolMessage to its call ID |
| [team.py](team.py) | Compose a subgraph and fork a completed checkpoint |
| [requirements.txt](requirements.txt) | Extra packages for this track |

## Configure the exhibit

Edit [langgraph/config.yaml](config.yaml) before running. Keep the time quoted and preserve the space at the end of each prefix.

```yaml
# Synthetic input shared by both scopes. No service or key is required.
exhibit: Orbit
room: Hall B
opening: "10:30"  # Local museum time, HH:MM
prefix: "Visitor information: "  # Unchanged release
draft: "Today: "                 # Only the answer binding changes
```

The baseline reads `prefix`. An `Edit` replaces that field with `draft` only on the candidate's answer. The other fields supply the local catalog and the explicit input for isolated execution.

## Run each lesson

```sh
python -m examples.runner langgraph prompt
python -m examples.runner langgraph chain
python -m examples.runner langgraph tools
python -m examples.runner langgraph team --scope workflow --compare
python -m examples.runner langgraph team --scope prompt --compare
python -m examples.check langgraph
```

Read the last line of each lesson's output. The first three commands run just the candidate. Compare the two team reports. Each workflow arm runs research and answer, reads the catalog once and stages one message. Each isolated arm runs answer alone with zero reads and zero staged messages. The candidate request digest matches between the two reports. Nothing is sent.

## Optional local API

```sh
uv pip install fastapi uvicorn
CONTEXTPLAY_LESSON_TRACK=langgraph python -m uvicorn examples.runner:create_app --factory --host 127.0.0.1 --port 8000
```

From a second terminal, request a comparison.

```sh
curl -fsS http://127.0.0.1:8000/execute \
  -H 'Content-Type: application/json' \
  -d '{"lesson":"team","scope":"workflow","compare":true}'
```

Expected fields in `arms.candidate` with the original YAML

```json
{"steps":["research","answer"],"answer":"Today: Orbit opens at 10:30 in Hall B.","catalog_reads":1,"messages_staged":1}
```

## Exercises

1. Set `draft` to `"Welcome! "`. Compare again and check that the baseline still starts with `Visitor information: `.
2. Change `room` to `Studio K`. Confirm that the lookup and the isolated answer both use the new room.
3. Compare the `paths` of chain and team. Identify the extra catalog node and check that a checkpoint preview leaves the read count at one.

## Troubleshooting

| Symptom | How to fix it |
| --- | --- |
| Cannot import examples | Run the module from the repository root. |
| Dependency missing | Activate the track environment and repeat the install command. |
| YAML validation error | Quote the time, use HH:MM and check the five field names. |
| Only one answer | Add `--compare` to request both arms. |
| No tool observations | Select the tools or team lesson in workflow scope. |
| HTTP 422 | Send only lesson, scope and a boolean compare flag. |

## Related reading

[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [Python basics](../python/README.md) and [Deep Agents](../deepagents/README.md). See [all six tracks](../README.md) to compare implementation styles.

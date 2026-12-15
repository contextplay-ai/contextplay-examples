# Python SDK museum guide

**Beginner to advanced** · Single prompt, chain, tool calling and multi-agent orchestration

Start with [quickstart.py](quickstart.py). Its three functions show exactly how to render an edited request, call a provider and compose two steps in an `Experiment`. Change the second prompt and check that the first step and the released recipe stay put.

The four lessons add observation to ordinary Python functions. The researcher owns the only catalog read. The writer sees its return value and stages an answer in memory.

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

[![Python research, answer and staged message preview](../diagrams/python.svg)](../diagrams/python.svg)

The optional [comparison harness](../lab/experiment.py) connects both paths to the same ContextPlay experiment. Choose workflow scope to run the native team. Prompt scope uses the supplied fact directly.

## Prerequisites and setup

Run from the repository root. Use uv and Python 3.13 for this standalone setup. Installation may need a network connection. The lessons use a synthetic catalog and an offline model. No API keys or running services are required.

```sh
uv venv --python 3.13 tmp/museum-python
. tmp/museum-python/bin/activate
uv pip install -e . -r examples/python/requirements.txt
```

## Project files

| File | What to look for |
| --- | --- |
| [prompt.py](prompt.py) | Observe the answer binding once and distinguish the model span from the provider attempt |
| [chain.py](chain.py) | Observe research and answer independently |
| [tools.py](tools.py) | Wrap the lookup with an observer |
| [team.py](team.py) | Keep the catalog behind the research function |
| [requirements.txt](requirements.txt) | Extra packages for this track |

## Configure the exhibit

Edit [python/config.yaml](config.yaml) before running. Keep the time quoted and preserve the space at the end of each prefix.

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
python -m examples.runner python prompt
python -m examples.runner python chain
python -m examples.runner python tools
python -m examples.runner python team --scope workflow --compare
python -m examples.runner python team --scope prompt --compare
python -m examples.check python
```

Read the last line of each lesson's output. The first three commands run just the candidate. Compare the two team reports. Each workflow arm runs research and answer, reads the catalog once and stages one message. Each isolated arm runs answer alone with zero reads and zero staged messages. The candidate request digest matches between the two reports. Nothing is sent.

Try `python -m examples.matrix python` to inspect the startup checks. In the single-prompt workflow, expect one `python/model` observation and one `python/provider` attempt for the same call. The isolated scope only emits the provider attempt. If the provider record is missing, the answer can still exist while `provider_evidence` reads `incomplete`.

## Optional local API

```sh
uv pip install fastapi uvicorn
CONTEXTPLAY_LESSON_TRACK=python python -m uvicorn examples.runner:create_app --factory --host 127.0.0.1 --port 8000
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
3. Run `python -m examples.python.quickstart` and find the saved request check. Why does changing the input fail before inference?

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

[LangGraph nodes](../langgraph/README.md) and [LangChain middleware](../langchain/README.md). See [all six tracks](../README.md) to compare implementation styles.

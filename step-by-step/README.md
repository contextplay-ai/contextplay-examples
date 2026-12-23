# Step-by-step examples

One small museum help desk, built at five levels in seven ways. Each file calls a real model, changes one instruction with ContextPlay and compares the two answers. The five frameworks run on Claude or OpenAI, plain Python and Node.js on Claude.

Read them on the site, where every file is built up step by step and explained. You do not need a copy of this repository to follow a page.

| Framework | Pages | Files |
| --- | --- | --- |
| LangGraph | [Read](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langgraph.html) | [langgraph/](langgraph) |
| LangChain | [Read](https://contextplay-ai.github.io/contextplay/docs/handbook/example-langchain.html) | [langchain/](langchain) |
| Deep Agents | [Read](https://contextplay-ai.github.io/contextplay/docs/handbook/example-deepagents.html) | [deepagents/](deepagents) |
| Google ADK | [Read](https://contextplay-ai.github.io/contextplay/docs/handbook/example-adk.html) | [adk/](adk) |
| CrewAI | [Read](https://contextplay-ai.github.io/contextplay/docs/handbook/example-crewai.html) | [crewai/](crewai) |
| Plain Python | [Read](https://contextplay-ai.github.io/contextplay/docs/handbook/example-python.html) | [python/](python) |
| Node.js | [Read](https://contextplay-ai.github.io/contextplay/docs/handbook/example-node.html) | [node/](node) |

| Level | File | What it shows |
| ---: | --- | --- |
| 1 | `simple_prompt.py` | Compare an old and a new instruction |
| 2 | `rag.py` | Change the instruction and keep the pages the search found |
| 3 | `one_tool.py` | Replay the last call without running the tool again |
| 4 | `many_tools.py` | See whether an edit changes the tools the agent picks |
| 5 | `multi_agent.py` | Edit one agent and follow the effect to the last one |

The Node.js files have the same names with a hyphen, such as `one-tool.mjs`. The code of the handbook's guides is in [guides/](guides), and the code of the [playbook](https://contextplay-ai.github.io/contextplay/learn/playbook/index.html) in [playbook/](playbook). [other-languages/](other-languages) holds the Go and Java programs, which the check compares with their pages but does not run.

## Run one file

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r langgraph/requirements.txt
export ANTHROPIC_API_KEY="paste-your-key-here"
.venv/bin/python langgraph/one_tool.py
```

Give each framework its own `.venv`. CrewAI cannot share one with the others, because it needs an older `anthropic` package. A run makes 3 to 16 model calls, billed to your key.

For Node.js:

```sh
npm install --prefix node
node node/one-tool.mjs
```

## Check the files without a key

[check.py](check.py) runs a framework's files on each provider they support, against [standin.py](standin.py), a scripted stand-in on your own machine. It needs Python 3.12 or later. [check_node.mjs](check_node.mjs) does the same for Node.js.

```sh
.venv/bin/python check.py langgraph
node check_node.mjs
```

The stand-in refuses requests that the real API would refuse, and answers only from facts it finds in the request. The check compares every request it received with what ContextPlay recorded: one call per arm in a prompt replay, no tool runs in it, and the edit in the candidate only. It proves the wiring. It says nothing about how a live model answers.

After you change a file, change its handbook page too, then compare the two:

```sh
.venv/bin/python check.py langgraph --pages ../../contextplay-docs
node check_node.mjs --pages ../../contextplay-docs
.venv/bin/python check.py playbook --playbook ../../contextplay-tutorials/playbook
```

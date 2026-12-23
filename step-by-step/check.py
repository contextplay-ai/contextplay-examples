"""Check one framework's examples offline, on both providers, against the scripted stand-in.

    python check.py langgraph
    python check.py langgraph --pages ../../contextplay-docs   # also compare the handbook pages
    python check.py langgraph --quickstarts ../../contextplay-tutorials/quickstarts   # and the quickstart
    python check.py playbook --playbook ../../contextplay-tutorials/playbook   # the playbook and its pages

It needs Python 3.12 or later and that framework's requirements. It never calls a real provider.
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from functools import partial
from importlib.util import find_spec
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = ["simple_prompt", "rag", "one_tool", "many_tools", "multi_agent"]
MODELS = [("anthropic", "claude-opus-5-6"), ("openai", "gpt-6.3-astra")]
TOOLS = {"search", "get_opening_time", "get_exhibit", "get_ticket_price", "get_bag_rule", "add_up"}


def sent(log):
    """Every request that reached the stand-in so far."""
    return [json.loads(line) for line in Path(log).read_text().splitlines()]


def drive(example, log):
    """Run one example as a program and check each ContextPlay run against what was really sent."""
    from runpy import run_path

    import contextplay

    ran, counted = [], 0
    source = Path(example).read_text()
    has_tools = TOOLS & set(re.findall(r"def (\w+)", source))

    def started(code, _):
        if code.co_filename != example:
            return sys.monitoring.DISABLE
        if code.co_name in TOOLS:
            ran.append(code.co_name)

    sys.monitoring.use_tool_id(4, "check")
    sys.monitoring.register_callback(4, sys.monitoring.events.PY_START, started)
    sys.monitoring.set_events(4, sys.monitoring.events.PY_START)
    original = contextplay.Experiment.run

    def run(self, scope, edit=None, **options):
        nonlocal counted
        before, ran[:] = len(sent(log)), []
        assert before == counted, "a model call was made outside ContextPlay"
        result = original(self, scope, edit, **options)
        bodies = [json.dumps(request["body"]) for request in sent(log)[before:]]
        calls = [len(arm["calls"]) for arm in result.values()]
        assert len(bodies) == sum(calls), f"{len(bodies)} requests were sent but {sum(calls)} calls were recorded"
        counted += len(bodies)
        if scope == "workflow":
            assert ran or not has_tools, "a workflow run used no tool"
        else:
            assert set(calls) == {1}, "a prompt replay makes one call per arm"
            assert not ran, f"a prompt replay ran {ran}"
        if edit:
            old, new = (json.dumps(text)[1:-1] for text in (self.release[edit.step][edit.field], edit.value))
            candidate, baseline = bodies[-calls[-1] :], bodies[: -calls[-1]]
            assert not any(new in body for body in baseline), "the edit reached the baseline"
            reached = any(new in body for body in candidate)
            assert reached == result["candidate"]["visited"], "`visited` does not match what was sent"
            assert reached or example.endswith("branch.py"), "the edit never reached the model"
            if scope == "prompt" and baseline:
                assert candidate[0].replace(new, old) == baseline[0], "the arms differ in more than the edit"
        return result

    contextplay.Experiment.run = run
    if find_spec("litellm"):  # it sends tool calls to the Responses API only at the address it knows as OpenAI's
        from litellm.responses import bridge_check

        bridge_check._OPENAI_API_HOST = "127.0.0.1"
    sys.path.insert(0, str(Path(example).parent))  # the playbook's files import desk.py next to them
    run_path(example, run_name="__main__")
    assert sent(log), "the example never called a model"
    assert "experiment" not in source or len(sent(log)) == counted, "a model call was made outside ContextPlay"


def compare_page(page, example, output):
    """The page's Python blocks, in order, are the file. Its text blocks show what the file prints."""
    text = page.read_text()
    fences = re.findall(r"^```(\w*)\n(.*?)^```$", text, re.M | re.S)
    shown = "\n".join(body for kind, body in fences if kind == "python")
    assert ast.dump(ast.parse(shown)) == ast.dump(ast.Module(ast.parse(example.read_text()).body[1:], [])), (
        f"{page.name}: the code blocks are not {example.name}")
    printed = "\n".join(body for kind, body in fences if kind == "text")
    for line in filter(None, map(str.strip, output.splitlines())):
        assert line in printed, f"{page.name}: the page does not show this output line: {line}"


def compare_other_languages(pages, prefix):
    """The Go and Java pages show their files word for word. Nothing here runs them."""
    for kind, file in (("go", "main.go"), ("java", "Museum.java")):
        page = pages / f"{prefix}{kind}.md"
        shown = re.findall(rf"^```{kind}\n(.*?)^```$", page.read_text(), re.M | re.S)
        assert "".join(shown).split() == (HERE / "other-languages" / kind / file).read_text().split(), (
            f"{page.name}: the code blocks are not {file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("framework", choices=sorted(path.parent.name for path in HERE.glob("*/requirements.txt")))
    parser.add_argument("levels", nargs="*", help="files to check, without .py. Default: all of them")
    parser.add_argument("--pages", type=Path, help="folder with the handbook's example pages")
    parser.add_argument("--quickstarts", type=Path, help="folder with the quickstarts, which use the first level")
    parser.add_argument("--playbook", type=Path, help="folder with the playbook's pages")
    options = parser.parse_args()
    joiner = "/" if options.framework in ("adk", "crewai") else ":"
    plain = options.framework in ("python", "guides", "playbook")  # Anthropic's own SDK, so one provider
    files = {path.stem for path in (HERE / options.framework).glob("*.py")} - {"desk"}  # the plays import desk.py
    assert options.framework in ("guides", "playbook") or files >= set(LEVELS), f"missing levels: {set(LEVELS) - files}"
    if options.playbook:
        compare_page(options.playbook / "README.md", HERE / "playbook" / "desk.py", "")
    if options.pages and options.framework == "guides":
        compare_other_languages(options.pages, "example-")
    if options.quickstarts and options.framework == "python":
        compare_other_languages(options.quickstarts, "")
    for level in options.levels or sorted(files, key=[*LEVELS, *sorted(files)].index):
        example = HERE / options.framework / f"{level}.py"
        for provider, model in MODELS[:1] if plain else MODELS:
            with tempfile.TemporaryDirectory() as home:
                log = Path(home, "requests.jsonl")
                log.touch()
                server = subprocess.Popen([sys.executable, HERE / "standin.py", "0", log], stdout=subprocess.PIPE, text=True)
                url = server.stdout.readline().strip()
                run = partial(
                    subprocess.run, capture_output=True, text=True, timeout=300,
                    cwd=home,  # an example may write files
                    env={
                        "PATH": os.environ["PATH"], "HOME": home,
                        "MODEL": model if plain else f"{provider}{joiner}{model}",
                        "ANTHROPIC_API_KEY": "offline", "ANTHROPIC_BASE_URL": url,
                        "OPENAI_API_KEY": "offline", "OPENAI_BASE_URL": f"{url}/v1",
                        "CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_TRACING_ENABLED": "false",
                        "OTEL_SDK_DISABLED": "true", "LANGSMITH_TRACING": "false",
                    },
                )
                try:
                    result = run([sys.executable, __file__, "--drive", example, log])
                    calls = len(sent(log))
                    if options.framework == "crewai" and level == "one_tool" and not result.returncode:
                        seen = run([sys.executable, HERE.parent / "scripts/observe.py", "crewai", example]).stderr
                        assert " tool=1 " in seen, f"scripts/observe.py did not count the tool call: {seen[-500:]}"
                finally:
                    server.terminate()
                refused = [request["error"] for request in sent(log) if request["error"]]
                if result.returncode or refused:
                    sys.exit(f"FAILED {options.framework}/{level}.py on {provider}\n{result.stdout}\n"
                             f"{result.stderr[-3000:]}\nrefused: {refused}")
                if options.pages:
                    kind = "" if options.framework == "guides" else f"example-{options.framework}-"
                    compare_page(options.pages / f"{kind}{level.replace('_', '-')}.md", example, result.stdout)
                if options.quickstarts and level == "simple_prompt":
                    compare_page(options.quickstarts / f"{options.framework}.md", example, result.stdout)
                if options.playbook:
                    [page] = options.playbook.glob(f"0?-{level.replace('_', '-')}.md")
                    compare_page(page, example, result.stdout)
                print(f"ok {options.framework}/{level}.py on {provider}, {calls} model calls")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--drive"]:
        drive(sys.argv[2], sys.argv[3])
    else:
        main()

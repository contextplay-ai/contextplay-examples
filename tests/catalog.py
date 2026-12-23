"""Check that every standalone example and its replay profile ship together."""

import ast
from hashlib import sha256
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
TRACKS = ("python", "langchain", "langgraph", "deepagents", "adk", "crewai")
# standalone.md describes this path as it appears in a core checkout.
CORE_ONLY = {("standalone.md", "../scripts/observe.yaml")}


def check_links() -> None:
    """Require relative links to files in this checkout, and core source links at the declared revision.

    Anchors are not checked.
    """
    revision = (ROOT / "CORE_REVISION").read_text().strip()
    for page in ROOT.rglob("*.md"):
        if {"site-packages", "node_modules"} & set(page.parts):
            continue
        name, body = page.relative_to(ROOT).as_posix(), page.read_text()
        for href in re.findall(r"\]\(([^)\s#]+)", body):
            if ":" in href or (name, href) in CORE_ONLY:
                continue
            target = (page.parent / href).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), (name, href)
        pins = re.findall(r"contextplay-ai/contextplay/(?:blob|tree)/([^/\s)#]+)", body)
        assert set(pins) <= {revision}, (name, pins)


def main() -> None:
    """Validate application syntax, reviewed chain digests and dependency pins."""
    check_links()
    for track in TRACKS:
        directory = ROOT / track
        standalone = directory / "standalone"
        assert {path.stem for path in standalone.glob("*.py")} == {
            "prompt", "chain", "tools", "team",
        }, track
        for source in standalone.glob("*.py"):
            compile(source.read_bytes(), str(source), "exec")
            lesson = directory / source.name
            for script in (source, lesson):
                for node in ast.walk(ast.parse(script.read_bytes(), filename=str(script))):
                    if isinstance(node, ast.ImportFrom):
                        assert not node.level and node.module, script
                        modules = [node.module]
                    elif isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    else:
                        continue
                    forbidden = {"examples", "shared", "lab"}
                    if script == source:
                        forbidden.add("contextplay")
                    assert all(name.split(".")[0] not in forbidden for name in modules), script
        profile = (standalone / "replay.yaml").read_text()
        digest = sha256((standalone / "chain.py").read_bytes()).hexdigest()
        assert re.search(r"^sha256: " + digest + r"$", profile, re.M), track
        packages = profile.split("packages:", 1)[1].split("binding:", 1)[0]
        expected = {f"{name}=={version}" for name, version in
                    re.findall(r"^  ([\w-]+): ([\w.]+)$", packages, re.M)}
        actual = {line for line in (standalone / "requirements.txt").read_text().splitlines()
                  if line and not line.startswith("#")}
        assert actual == expected, track


if __name__ == "__main__":
    main()

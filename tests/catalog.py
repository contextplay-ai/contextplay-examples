"""Check that every standalone example and its replay profile ship together."""

from hashlib import sha256
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
TRACKS = ("python", "langchain", "langgraph", "deepagents", "adk", "crewai")


def main() -> None:
    """Validate application syntax, reviewed chain digests and dependency pins."""
    for track in TRACKS:
        directory = ROOT / "examples" / track
        standalone = directory / "standalone"
        assert {path.stem for path in standalone.glob("*.py")} == {
            "prompt", "chain", "tools", "team",
        }, track
        for source in standalone.glob("*.py"):
            compile(source.read_bytes(), str(source), "exec")
        profile = (standalone / "replay.yaml").read_text()
        digest = sha256((standalone / "chain.py").read_bytes()).hexdigest()
        assert re.search(r"^sha256: " + digest + r"$", profile, re.M), track
        packages = profile.split("packages:", 1)[1].split("binding:", 1)[0]
        expected = {f"{name}=={version}" for name, version in
                    re.findall(r"^  ([\w-]+): ([\w.]+)$", packages, re.M)}
        actual = {line for line in (directory / "requirements.txt").read_text().splitlines()
                  if line and not line.startswith("#")}
        assert actual == expected, track


if __name__ == "__main__":
    main()

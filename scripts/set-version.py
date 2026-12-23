"""Sets the version of every package to a release's: scripts/set-version.py v1.2.3

In the repository all of them are 0.0.0, and the LangChain packages depend on that exact SDK.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def replace(path: str, old: str, new: str) -> None:
    file = ROOT / path
    text = file.read_text()
    if text.count(old) != 1:
        sys.exit(f"{path} must have {old} once")
    file.write_text(text.replace(old, new))


def main(tag: str) -> None:
    match = re.fullmatch(r"v((0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*))", tag)
    if not match:
        sys.exit(f"{tag} is not a release tag, such as v1.2.3")
    version, major, minor = match[1], int(match[2]), int(match[3])
    if major == minor == 0:
        sys.exit("versions start at 0.1.0: npm reads ^0.0.x as that exact version")
    # Until 1.0.0, a minor version can break. npm's ^ means the same.
    next_breaking = f"{major + 1}" if major else f"0.{minor + 1}"

    for package in ("bluebear-sdk", "bluebear-langchain"):
        replace(f"python/{package}/pyproject.toml", 'version = "0.0.0"', f'version = "{version}"')
        replace(f"ts/{package}/package.json", '"version": "0.0.0"', f'"version": "{version}"')
    replace("python/bluebear-langchain/pyproject.toml", '"bluebear-sdk==0.0.0"', f'"bluebear-sdk>={version},<{next_breaking}"')
    replace("ts/bluebear-langchain/package.json", '"@bluebear-io/sdk": "0.0.0"', f'"@bluebear-io/sdk": "^{version}"')


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: scripts/set-version.py v1.2.3")
    main(sys.argv[1])

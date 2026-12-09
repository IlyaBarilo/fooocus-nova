"""Read the build identity from the packaged GitHub release tag."""

import json
from pathlib import Path
import re


BUILD_INFO = Path(__file__).with_name("build_info.json")


def version_from_tag(tag: str) -> str:
    if not isinstance(tag, str) or not re.fullmatch(r"v[0-9]+(?:\.[0-9]+){0,3}", tag):
        raise ValueError(f"Expected a release tag such as v0.1.0, received {tag!r}")
    return tag[1:]


def read_release_version(path: Path = BUILD_INFO) -> str | None:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        return version_from_tag(metadata["release_tag"])
    except (OSError, KeyError, TypeError, ValueError):
        return None

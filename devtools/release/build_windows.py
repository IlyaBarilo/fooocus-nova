"""Package the source-based Windows installer for a Fooocus Nova release."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.classic.release_version import BUILD_INFO, version_from_tag
from installer.install import bundle_app


def build_windows(tag, output):
    version_from_tag(tag)
    output.mkdir(parents=True, exist_ok=True)
    name = f"Fooocus-Nova-Windows-{tag}"
    archive = output / f"{name}.zip"
    checksum = output / f"{archive.name}.sha256"
    with tempfile.TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        bundle_app(work)
        app = work / "App"
        metadata = app / BUILD_INFO.relative_to(ROOT)
        metadata.write_text(json.dumps({"release_tag": tag}, indent=2) + "\n", encoding="utf-8")
        temporary = work / archive.name
        with ZipFile(temporary, "w", ZIP_DEFLATED) as package:
            for path in sorted(app.rglob("*")):
                if path.is_file():
                    package.write(path, f"{name}/{path.relative_to(app).as_posix()}")
        digest = sha256(temporary.read_bytes()).hexdigest()
        temporary.replace(archive)
        checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    return archive, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "local/dist")
    args = parser.parse_args()
    for path in build_windows(args.tag, args.output):
        print(path)


if __name__ == "__main__":
    main()

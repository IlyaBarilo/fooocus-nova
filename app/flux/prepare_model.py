"""Install the pinned official Diffusers snapshot into the local model cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from installer.install import CACHE, manifest_for

MANIFEST = manifest_for("flux")
MODEL_DIR = CACHE / "flux-models" / MANIFEST["revision"]


def matches(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == item["sha256"]


def install(item, check, reusable=None):
    target = MODEL_DIR / item["path"]
    if matches(target, item):
        return
    if check:
        raise ValueError(f"Missing or damaged: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    previous = (reusable or {}).get(item["sha256"])
    if previous and matches(previous, item):
        link = target.with_name(target.name + ".link")
        try:
            link.unlink(missing_ok=True)
            os.link(previous, link)
            os.replace(link, target)
            print("Reused", item["path"], flush=True)
            return
        except OSError:
            link.unlink(missing_ok=True)
    if not part.exists() or part.stat().st_size != item["bytes"]:
        url = f"https://huggingface.co/{MANIFEST['repository']}/resolve/{MANIFEST['revision']}/{item['path']}"
        print("Downloading", item["path"], flush=True)
        subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                        "--continue-at", "-", "--output", str(part), url], check=True)
    if not matches(part, item):
        part.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch: {item['path']}. Run setup again to retry.")
    os.replace(part, target)
    print("Verified", item["path"], flush=True)


def main():
    global MANIFEST, MODEL_DIR
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["flux", "qwen", "qwen-lightning", "lama", "zimage", "zimage-base", "qwen2512", "qwen2512-lightning",
                                            "swin2sr-x2", "swin2sr-x4", "swin2sr-jpeg", "swin2sr-lightweight", "swin2sr-realworld",
                                            "realesrgan-photo", "realesrgan-anime", "nomosuni-span"], default="flux")
    parser.add_argument("--check", action="store_true", help="Only verify installed files")
    args = parser.parse_args()
    MANIFEST = manifest_for(args.model)
    MODEL_DIR = CACHE / (args.model + "-models") / MANIFEST["revision"]
    reusable = {}
    if not args.check:
        for name in ("flux", "qwen", "qwen2512", "zimage", "zimage-base"):
            if name == args.model:
                continue
            other = manifest_for(name)
            directory = CACHE / (name + "-models") / other["revision"]
            for item in other["files"]:
                path = directory / item["path"]
                if path.is_file():
                    reusable[item["sha256"]] = path
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with (MODEL_DIR / ".setup.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        with ThreadPoolExecutor(max_workers=10 if args.model == "qwen" else 4) as pool:
            list(pool.map(lambda item: install(item, args.check, reusable), MANIFEST["files"]))
    print(MANIFEST["repository"], "ready:", MODEL_DIR)


if __name__ == "__main__":
    main()

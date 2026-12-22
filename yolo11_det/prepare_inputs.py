"""Fetch this model's fixed inputs, or check a prepared directory offline."""
import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

MODEL = Path(__file__).resolve().parent
# This snapshot is retained in the history of the results branch.
REVISION = "63bf67f7bd28003416269598f219de9883ea56b3"
BASE = f"https://raw.githubusercontent.com/Kafka-Hatsune/Baidu_HIT_CiNN/{REVISION}"


def verify(path, entry):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if path.stat().st_size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {entry['file']} (expected {entry['sha256']})")


def prepare_inputs(check=False, prefix=""):
    mirror = os.getenv("CINN_INPUT_ROOT")
    manifest = json.loads((MODEL / "asset_manifest.json").read_text(encoding="utf-8"))
    entries = [e for e in manifest if e["kind"] == "asset" and e["file"].startswith(prefix)]
    if not entries:
        raise ValueError(f"No matching inputs in {MODEL.name}/asset_manifest.json")
    for entry in entries:
        name = entry["file"]
        target = MODEL / name
        if not name.startswith(("data/", "assets/")) or ".." in target.parts:
            raise ValueError(f"Invalid input path: {name}")
        if target.exists() or check:
            verify(target, entry)
            continue
        if MODEL not in target.resolve().parents:
            raise ValueError(f"Refusing to write outside {MODEL}: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        relative = f"{MODEL.name}/{name}"
        if mirror:
            source = (Path(mirror).expanduser() / relative).resolve().as_uri()
        else:
            source = f"{BASE}/{relative}"
        print(f"Preparing {relative} ({entry['bytes']} bytes)", flush=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            staged = Path(directory) / "input"
            with urllib.request.urlopen(source, timeout=120) as response, staged.open("wb") as output:
                shutil.copyfileobj(response, output)
            verify(staged, entry)
            try:
                # Publish the verified file atomically, without replacing a concurrent writer.
                os.link(staged, target)
            except FileExistsError:
                verify(target, entry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify local inputs, never download")
    parser.add_argument("--prefix", default="", help="Only prepare matching paths, e.g. data/train/")
    args = parser.parse_args()
    try:
        prepare_inputs(args.check, args.prefix)
    except (HTTPException, OSError, ValueError) as exc:
        parser.exit(1, f"{MODEL.name}: {exc}. Check local inputs or set CINN_INPUT_ROOT to a results checkout.\n")
    print(f"{MODEL.name}: input SHA-256 checks passed")

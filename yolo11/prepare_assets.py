"""Download and verify the pinned official classification checkpoint and inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parent
SOURCE = json.loads((ROOT / "source.json").read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(checkpoint):
    for path, expected in (
        (checkpoint, SOURCE["weights_sha256"]),
        (ROOT / "upstream/yolo11.py", SOURCE["source_sha256"]),
        (ROOT / "data/data.npz", SOURCE["data_sha256"]),
        (ROOT / "data/manifest.json", SOURCE["data_manifest_sha256"]),
    ):
        if digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
    if checkpoint.stat().st_size != SOURCE["weights_bytes"]:
        raise ValueError("Checkpoint size mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not args.checkpoint.exists():
        temporary = args.checkpoint.with_suffix(".part")
        print("Downloading " + SOURCE["weights_url"], flush=True)
        with urllib.request.urlopen(SOURCE["weights_url"], timeout=120) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        if digest(temporary) != SOURCE["weights_sha256"]:
            raise ValueError("Downloaded checkpoint SHA-256 mismatch")
        temporary.replace(args.checkpoint)
    verify(args.checkpoint)
    print("Official weights, source and regression inputs verified", flush=True)


if __name__ == "__main__":
    main()

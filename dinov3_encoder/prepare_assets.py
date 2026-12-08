"""Download and verify this model's pinned public artifacts."""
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
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download(url, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        print("Downloading " + url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        if digest(temporary) != expected:
            raise ValueError("Downloaded artifact SHA-256 mismatch: " + str(path))
        temporary.replace(path)
    if digest(path) != expected:
        raise ValueError("Artifact SHA-256 mismatch: " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    download(SOURCE["weights_url"], args.checkpoint, SOURCE["weights_sha256"])
    if digest(ROOT / "upstream/dinov3.py") != SOURCE["source_sha256"]:
        raise ValueError("Vendored DINOv3 source SHA-256 mismatch")
    print("Pinned assets verified", flush=True)


if __name__ == "__main__":
    main()

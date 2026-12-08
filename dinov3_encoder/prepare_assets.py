"""Download and verify this model's pinned public artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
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
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    download(SOURCE["weights_url"], args.checkpoint, SOURCE["weights_sha256"])
    if args.source is not None:
        marker = args.source / "SOURCE_COMMIT"
        if not args.source.exists():
            cache = ROOT / ".cache"
            archive = cache / "PaddleYOLO.tar.gz"
            download(SOURCE["archive_url"], archive, SOURCE["archive_sha256"])
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                with tarfile.open(archive) as stream:
                    base = Path(temporary).resolve()
                    for member in stream.getmembers():
                        if base not in (base / member.name).resolve().parents:
                            raise ValueError("Invalid archive path")
                    stream.extractall(base)
                unpacked = Path(temporary) / ("PaddleYOLO-" + SOURCE["commit"])
                subprocess.run(["patch", "--batch", "-p1", "-i", str(ROOT / "patches/import-indent.patch")], cwd=unpacked, check=True)
                (unpacked / "SOURCE_COMMIT").write_text(SOURCE["commit"] + "\n")
                args.source.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(unpacked), str(args.source))
        if not marker.is_file() or marker.read_text().strip() != SOURCE["commit"]:
            raise ValueError("External source lacks the pinned SOURCE_COMMIT marker")
        for relative, expected in json.loads((ROOT / "source_files.json").read_text()).items():
            if digest(args.source / relative) != expected:
                raise ValueError("Pinned source file differs: " + relative)
    else:
        if digest(ROOT / "upstream/dinov3.py") != SOURCE["source_sha256"]:
            raise ValueError("Vendored DINOv3 source SHA-256 mismatch")
    print("Pinned assets verified", flush=True)


if __name__ == "__main__":
    main()

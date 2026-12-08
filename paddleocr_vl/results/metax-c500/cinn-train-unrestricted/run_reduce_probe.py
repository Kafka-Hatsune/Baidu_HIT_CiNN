"""Call the host-side CINN transform using a Paddle CMake build and libcinnapi."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def main():
    wheel_libs = Path(sysconfig.get_path("purelib")) / "paddle" / "libs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Paddle build containing compile_commands.json")
    parser.add_argument("--cinn-lib", type=Path, default=wheel_libs / "libcinnapi.so")
    args = parser.parse_args()
    library = args.cinn_lib.resolve(strict=True)
    entries = json.loads((args.build / "compile_commands.json").read_text())
    entry = next((e for e in entries if e["file"].endswith("/trivial_op_impl.cc")), None)
    if entry is None:
        parser.error("The build has no compile command for trivial_op_impl.cc")
    command = entry.get("arguments") or shlex.split(entry["command"])
    # Reuse the headers and defines of the transform's own translation unit.
    flags = []
    tokens = iter(command[1:])
    for token in tokens:
        if token in ("-D", "-I", "-isystem", "-iquote"):
            flags.extend((token, next(tokens)))
        elif token.startswith(("-D", "-I", "-std=", "-isystem", "-iquote")):
            flags.append(token)

    src = Path(__file__).resolve().with_name("probe_reduce_range.cc")
    env = os.environ.copy()
    dirs = [str(library.parent), str(wheel_libs), env.get("LD_LIBRARY_PATH", "")]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, dirs))
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(
            ["g++", *flags, "-O2", "-ffunction-sections", "-fdata-sections", str(src),
             "-Wl,--gc-sections", str(library), f"-L{wheel_libs}", "-lcommon", "-lphi_core",
             "-o", str(exe)], cwd=entry["directory"], env=env, check=True)
        deps = subprocess.check_output(["ldd", str(exe)], env=env, text=True)
        loaded = next(line.split("=>")[1].split()[0] for line in deps.splitlines()
                      if line.strip().startswith("libcinnapi.so =>"))
        if not library.samefile(loaded):
            raise RuntimeError(f"Requested {library} but resolved {loaded}")
        print(f"CINN library: {loaded}", file=sys.stderr)
        subprocess.run([str(exe)], env=env, check=True)


if __name__ == "__main__":
    main()
